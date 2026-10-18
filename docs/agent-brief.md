# MathMotion — agent brief (read fully before starting)

MathMotion is a Next.js 16 static site that teaches all of mathematics with live, interactive
visuals in the style of Alan Becker's "Animation vs. Math" (black grid, white glyphs, one orange
accent, a mascot "Dot" — an orange stick figure). Repo docs you MUST read first, in your worktree:
- `docs/lesson-authoring.md` — lesson MDX format, 6-step template, MDX gotchas, component table
- `docs/visual-authoring.md` — how to build an auto-registered visual component
- `content/L4/euler/euler-formula.mdx` — the reference lesson (copy its shape and quality)
- `content/curriculum.json` — every lesson id, its level/topic, prerequisites ("pre") and planned visual
- skim 2–3 existing visuals (100+ exist — browse `components/visuals/**` and `/components` gallery; REUSE generic ones: `multivar/VectorField` (fields, flows, phase portraits, slope fields), `multivar/Surface3D` (surfaces, gradient descent), `linalg/MatrixTransform` (2×2/3×3 maps, eigen), `probability/*` (seeded sims via `useSim`, `lib/math/probability.ts`), `geometry/GeometryBoard` (JSXGraph))

## Your job
You own a package of lessons (listed in your prompt). For each lesson:
1. Build the **signature visual** the curriculum's `visual` field describes, unless an existing
   visual already does it well. A visual may serve several of your lessons (make it props-driven).
   New visuals go in `components/visuals/<your-area>/<Name>.tsx` following docs/visual-authoring.md.
   Pure math goes in `lib/math/<area>.ts` with Vitest tests in `tests/unit/<area>.test.ts`.
2. Write the lesson at `content/<level>/<topic>/<id>.mdx` (directories from curriculum.json).
   Follow docs/lesson-authoring.md exactly: frontmatter (prerequisites MUST equal curriculum "pre"),
   Hook / Play / See / NameIt / Try, Intuition→Student→Rigorous `<Depth>` blocks, ≤60 words of prose
   between visuals, analogy + where it breaks, a `<LinkedFormula>` whose colours match the visual,
   3–5 exercises mixing `<Exercise>` and visual `task`s, real cited sources, realWorld hook, never
   "obviously/trivially/clearly". Every numeric answer must be verified (use node).
   Pitch: Hook/Play readable by a 12-year-old; Rigorous blocks correct at university level.

## Verify (all must pass before you finish)
Work ONLY inside your worktree directory (given in your prompt). Use your PORT (given).
```bash
npm run gen && npx tsc --noEmit && npx eslint <your files>
npm test                                     # all unit tests
node scripts/check-mdx.mjs content/...       # each of your lessons → ✓
npm run build                                # static export to out/
(npx serve out -l $PORT &) ; sleep 2
PORT=$PORT ONLY=id1,id2,... npx playwright test tests/e2e/lessons.spec.ts --project=desktop --project=mobile
node scripts/shot.mjs http://localhost:$PORT/learn/<level>/<topic>/<id>/ /tmp/<id>.png 1280 --full
node scripts/shot.mjs http://localhost:$PORT/learn/<level>/<topic>/<id>/ /tmp/<id>-m.png 375 --full
```
**Look at the screenshots** (Read the PNG files) for every lesson, desktop and 375 px: visuals
render, nothing overlaps or overflows, text is readable in the dark theme, controls fit. Fix and
re-check. `shot.mjs` prints console errors and KaTeX errors — they must be empty/0. Also check
`http://localhost:$PORT/components/#<Name>` for each new visual. Kill your serve process at the end
(`pkill -f "serve out -l $PORT"`).

## Rules
- Do NOT edit shared files: `content/curriculum.json`, `locales/`, `app/`, `lib/curriculum.ts`,
  `scripts/`, `docs/`, other people's lesson files, `components/lesson/*`, `components/ui/*`.
  You MAY make small backward-compatible fixes to an existing visual if it blocks you; say so in
  your report. Never edit `*.gen.*` files (generated).
- No new npm dependencies. No `git push`. Do not touch other worktrees or the main checkout.
- Commit your work on your branch in your worktree when everything passes:
  `git add -A && git commit -m "<package>: lessons + visuals"` (end message with
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`).
- Final report (short): lessons written, visuals built (name → one line), test results
  (unit/e2e counts), anything you could not finish or any shared-file fix.

## Notes (learned from earlier phases)
- `npx tsc --noEmit` reports `LayoutProps` missing until the first `npm run build` (Next generates it) — ignore that one.
- Visual names are global (auto-registry fails on duplicates) and other agents work in parallel:
  give new visuals specific names (e.g. `HeatGrid`, not `Grid`). Names listed in your prompt are yours.
- `<MathText>` (prompts/hints) supports `$math$`, `**bold**`, `*italic*`.
- Every lesson page is axe-scanned in e2e at 375 px and desktop: SVGs containing focusable
  handles use `role="group"` (not `role="img"`); anything that scrolls horizontally needs `tabIndex={0}`;
  buttons need text names.
- Long display formulas: split with `\begin{aligned}` or several `<M display>` so they fit 375 px.
