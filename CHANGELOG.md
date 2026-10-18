# Changelog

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
