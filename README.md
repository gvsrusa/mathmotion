# MathMotion

Interactive visual math, from counting to quantum — in the style of Alan Becker's
*Animation vs. Math*: black grid, white glyphs, one orange accent, and **Dot**, a stick-figure
guide. Every lesson is built around a live visual you can drag, and follows the same six steps:
**Hook → Play → See → Name it → Try → Connect**.

> **Status & how to continue:** see [`docs/ROADMAP.md`](docs/ROADMAP.md) — phase status, what is
> pending and exact resume steps. All five phases are done: 357 lessons, from counting (L0) to
> quantum computing and the Langlands program (L9), then 142 AI lessons (L10–L15) from search and
> decision trees to transformers, RLHF and diffusion. 362 live visuals.

## Run it

```bash
npm install
npm run dev            # http://localhost:3000
npm run build          # static export to out/ + offline service worker
npm start              # serve out/ on :3000
npm test               # Vitest: math modules, curriculum graph, search, parsing
npm run check:content  # validate lesson MDX (frontmatter ↔ curriculum, components, steps)
npm run test:e2e       # Playwright (+ axe) against out/, desktop and 375 px
```

## Folder structure

```
app/                     routes (static export)
  page.tsx               hero: the e^{iπ} scene (GSAP timeline)
  map/                   Knowledge Map (galaxy + list view, "path to X")
  learn/[level]/[topic]/[lesson]/   lessons (MDX)
  playground/ symbols/ history/ paths/ components/ (gallery)
  me/ review/            progress dashboard; spaced-repetition review + daily challenge
components/
  visuals/               reusable visuals (NumberLine, UnitCircle, FunctionPlot, RiemannSum,
                         SeriesBuilder, ComplexPlane, Helix3D, FormulaMorph, LinkedFormula,
                         Mascot, SlopeExplorer, SecantTangent, DotGroups, FractionPizza,
                         PythagorasProof) + lazy registry (index.tsx)
  lesson/                6-step template, depth toggle, exercises, tasks, lesson context
  ui/                    header, search (⌘K), Explain This, map, hero, providers
content/
  curriculum.json        ALL topics L0–L15 (357 nodes, prerequisite edges) — the map's source
  <level>/<topic>/<id>.mdx  built lessons; frontmatter must match curriculum.json
  symbols.json history.json paths.json
lib/                     math modules (unit-tested), curriculum graph, search, explain, i18n
locales/en.json          every UI string
docs/lesson-authoring.md how to write a lesson + full component prop reference
scripts/                 check-mdx, build-sw (offline precache), icons
tests/unit, tests/e2e
```

## Frontmatter schema

```yaml
id: euler-formula            # node id in content/curriculum.json
title: "Euler's Formula: e^{iπ} = −1"
level: L4
topic: euler
summary: "One-line hook"
prerequisites: [taylor-series, complex-rotation, sine-cosine-waves, exponential-functions]  # = curriculum
next: [fourier-series, holomorphic-maps]
tags: [flagship, complex, history]
depth: [intuition, student, rigorous]
sources: ["Wikipedia: Euler's formula", "Needham, Visual Complex Analysis"]
realWorld: "Why should I care?"
```

## Design tokens

Dark-first: `--bg #000`, `--surface #0b0b0b`, faint 40 px grid, `--ink #fff`, one accent
`--accent #ff7a00`. Symbol↔visual link colours use the colour-blind-safe Okabe–Ito palette
(`--link-1…4`; slot 5 is the accent). Light theme via the header toggle (`data-theme="light"`).
Motion durations collapse to 0 under `prefers-reduced-motion` or the header's motion toggle.

## Defaults & deliberate deviations from the brief

- **Phased build.** Lessons were added phase by phase (see ROADMAP); the stub page for nodes
  without MDX still exists for any node added to the curriculum later.
- **Map source.** `curriculum.json` holds every node; lesson frontmatter must equal it for built
  lessons (enforced by `npm run check:content`) instead of ~200 empty MDX files.
- **Knowledge map** uses d3-force (layout computed at build time) + SVG; Sigma.js only pays off
  past ~1000 nodes. **JSXGraph** powers `GeometryBoard` (compass & straightedge).
- **FormulaMorph** morphs KaTeX tokens (shared tokens glide via Motion layout animations);
  **flubber** path interpolation is used for shape morphs (pizza ↔ bar model). True glyph-outline
  morphing would need font outlines.
- **PWA**: hand-written service worker (`scripts/build-sw.mjs`) precaching the app shell (~12 MB);
  lessons cache on first visit, or all at once via the footer's "Save all lessons for offline".
- **i18n**: one locale file + a tiny `t()`; lesson prose is English MDX.
- **Body font** is the system UI stack (a web font cost ~0.7 s LCP on mobile); glyphs use
  JetBrains Mono.
- **Symbol dictionary** "mini visuals" are rendered examples, not animations.

## Accessibility

Every interactive has keyboard control (sliders: arrows/Home/End; points: arrows; space
plays/pauses), an ARIA live region narrates what visuals do, linked symbols have toggle chips,
math is readable via KaTeX MathML, reduced-motion shows static key frames, and axe runs on
every main route at 375 px and desktop in CI tests.
