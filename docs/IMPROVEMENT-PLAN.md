# MathMotion 1.1 — features & graphics plan

_Written 2026-10-18, after 1.0.0 (215 lessons, 200+ visuals, 698 exercises)._

## Research summary

| Source | Finding | What it means here |
|---|---|---|
| Brilliant "Our method" (brilliant.org/about) | Core loop = targeted practice + **spaced repetition in weak areas** + **interleaving** (mixed problems so the learner must pick the method); fun via streaks & leagues | We have 698 graded exercises but each is seen once. A review queue is the biggest learning win. |
| Brilliant reviews 2026 (Headway, Nibble) | Users stay for streaks, daily goals, badges, progress tracking; top complaint: "without spaced repetition, retention is hit-or-miss" | Add a daily challenge + badges + a progress page; make review the thing streaks reward. |
| Trophy, "gamified study apps" 2026 | Attach rewards to the actions that improve learning (retrieval, spaced review), not to clicks | XP for review answers; badges for review milestones, not just page visits. |
| Funexpected / Pitchford RCT (PMC6366442) | Spaced revisiting + instant feedback drives early-math gains | Leitner-box scheduling with instant feedback reuses our `<Exercise>`. |
| Mathigon / Desmos / 3Blue1Brown | Playground-first, shareable, beautiful visuals; one strong visual identity | More sandboxes in Playground; generative level art in our black-grid/orange style. |

Gaps in the app today: progress is a flat XP number in the header; no "continue where I left
off"; no recommendation of what to do next; exercises are never revisited; Playground lacks
several of our best visuals (Epicycles, Lorenz, Bloch sphere); home page level cards are text-only.

## Phases

Status: Phases 1–4 implemented on branch `v1.1-features` (1.1.0).

### Phase 1 — Progress page & "continue"
- `lib/progress.ts`: record `last` (last lesson opened) and `review` state (see Phase 2).
- `lib/stats.ts` (pure, unit-tested): per-level completion, **ready-next** lessons (built, not done,
  every prerequisite done), badges derived from progress (no extra storage).
- `/me` "My progress" page: level progress rings (SVG), 12-week activity heatmap, XP/streak,
  badges grid, "Continue" + "Ready next" lists. Header XP links to it.
- Home: "Continue: <lesson>" banner when there is a last lesson.

### Phase 2 — Review & daily challenge
- `scripts/gen.mjs` extracts every `<Exercise>` from lesson MDX (MDX AST, not regex) into
  `lib/exercises.gen.json` (lazy-loaded chunk, only on `/review`).
- `lib/review.ts` (pure, unit-tested): Leitner boxes 1–5 with intervals 1/2/4/8/16 days; due queue
  from completed lessons, **interleaved** round-robin across lessons, 10 per session; daily
  challenge = deterministic pick by date.
- `/review` page: daily challenge card + session of due cards using the existing `<Exercise>`
  (new optional `onResult` prop). Correct → box+1, wrong → box 1. XP via the existing flow.
- Header nav + home link "Review (n due)".

### Phase 3 — Graphics
- Generative **level emblems** (pure SVG, server-rendered, one per level L0–L9: dots, number line,
  parabola, sine, e^{iθ} spiral, grid shear, bell curve, Lorenz, torus knot, Bloch sphere) on home
  level cards and `/me` rings.
- **Lesson-complete celebration**: accent particle burst + Dot cheer (CSS only; static under
  reduced motion).
- Knowledge map: "ready next" nodes pulse (glow ring) so the map shows where to go.
- Playground: add Epicycles (draw → Fourier), Lorenz attractor, Bloch sphere; jump-nav at top.

### Phase 4 — Gate & release
- Unit tests: stats, review scheduler, exercise extraction count.
- E2E: `/me`, `/review` in `ROUTES` (axe at 375 px + desktop, no horizontal scroll); review flow test.
- `npm test && npm run check:content && npx eslint . && npm run build && npx playwright test`.
- CHANGELOG 1.1.0, README route list, ROADMAP status. Push only after the user says so
  (push to main auto-deploys to Cloudflare).

## Deliberately skipped
- Accounts / cloud sync (static site, localStorage only) — add when a backend exists.
- AI tutor — needs a server + keys; out of scope for a static export.
- Leagues / leaderboards — need other users' data.
- Per-lesson OG images — nice, not learning-critical.
