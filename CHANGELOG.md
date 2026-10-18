# Changelog

## 0.2.0 — Phase 2: L0–L5 + probability & statistics — 2026-10-18

- 89 new lessons (101 total): all of L0 Foundations, L1 Pre-algebra, L2 Algebra, L3 Geometry &
  Trigonometry, L4 Calculus, L5 Linear Algebra, plus L6 probability & statistics.
- 78 new auto-registered visuals, including the reusable MatrixTransform (2D + 3D), Surface3D
  (slices, gradients, descent, double-integral columns), VectorField (div/curl probe, flow,
  phase portraits, line integrals, Green), GridWarp (Jacobian), GeometryBoard (JSXGraph compass &
  straightedge), ProbabilitySim / GaltonBoard / CLTSim / MontyHall, ConeSlice3D, Polyhedron3D…
- Playground: 3D surface plotter, vector field & phase portrait, matrix transformer, geometry
  constructor, probability simulator.
- Infrastructure: visuals self-register (`scripts/gen.mjs`), built lessons derived from MDX,
  parallel-safe tooling (PORT/ONLY, `scripts/shot.mjs`), app-shell offline precache with
  "save all lessons for offline".
- Tests: 201 unit tests; 265 Playwright tests, now including an axe scan of every lesson at
  375 px and desktop.

## 0.1.0 — Phase 1 (MVP) — 2026-10-18

- Next.js 16 static export (App Router, TypeScript, Tailwind v4), dark-first design system with
  light theme, reduced-motion mode, ARIA narration, i18n-ready strings.
- Knowledge Map: all 215 topics L0–L9 with prerequisite edges (acyclic, unit-tested); galaxy view
  with semantic zoom, pan/pinch, completed-node glow, "path to X"; accessible list view.
- 12 complete lessons on the 6-step template with Intuition/Student/Rigorous depth, 3–5 exercises
  each, colour-linked formulas and cited sources. Flagship: Euler's formula (rotating point →
  projections → 3D helix → series spiral → e^{iπ} = −1).
- Reusable visuals (see /components), Dot the mascot, GSAP hero recreation of the e^{iπ} scene.
- Playground (function plotter with auto sliders, complex-plane mapper, Explain This), symbol
  dictionary, history timeline, 5 curated paths, ⌘K fuzzy search (∇ → gradient/div/curl).
- Progress, XP and streaks in localStorage. Offline PWA.
- Tests: 29 Vitest unit tests (e.g. Taylor sum of e^{iπ} → −1 within 1e-9), 69 Playwright tests
  incl. axe on 10 routes × 2 viewports, offline reload, keyboard, reduced motion.
- Lighthouse (mobile): accessibility/best-practices/SEO 100 on all measured routes; performance
  home 93, map 97, lessons 89–91, playground 71 (mathjs).

### Known gaps → Phase 2+
- Playground performance (mathjs up front); lesson LCP ~3.5 s on simulated slow 4G.
- JSXGraph constructions, 3D surfaces, fractal / probability / graph tools, Web Workers.
- Remaining L0–L4, linear algebra, probability lessons (Phase 2); L6–L8 (Phase 3); L9 + quantum
  circuit simulator (Phase 4).
