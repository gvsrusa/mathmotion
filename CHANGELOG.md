# Changelog

## 2.0.0: Phase 5, AI levels L10–L15 (2026-10-21)

The plan and the research behind it are in `docs/AI-PLAN.md`. The quality bar and the kits are
documented in `docs/ai-brief.md`.

- **142 new lessons in six new levels.** Every lesson has a live visual that runs the real
  algorithm, a "break it" moment, and Intuition, Student and Rigorous depths. Every lesson cites
  its original papers.
  - **L10 Classical AI:** agents, search, games, CSP, SAT, logic, planning, Bayes nets and
    decision theory.
  - **L11 Machine Learning:** foundations and evaluation, linear models, SVM and kernels,
    Gaussian processes, trees and ensembles, clustering, PCA/t-SNE/autoencoders and
    probabilistic models.
  - **L12 Neural Networks:** perceptron through autodiff, deep-net training tricks, and
    optimizers.
  - **L13 Vision & Language:** CNNs (draw a doodle and watch the network), detection and
    segmentation, ViT and CLIP, tokens, embeddings, RNNs and transformers.
  - **L14 Large Language Models:** walkthrough, sampling, scaling laws, KV cache, MoE, LoRA,
    SFT, RLHF and DPO (real fine-tuning in the browser), prompting, chain-of-thought, RAG,
    HNSW and agents.
  - **L15 Generative, RL & Safety:** VAE, GAN, flows, diffusion and flow matching (exact),
    tabular and deep RL, MCTS, GNNs, interpretability (induction circuits, superposition,
    SAEs), adversarial examples, fairness, calibration, alignment and evals.
- **ML core with no dependencies:**
  - an MLP with a trainer Web Worker (`lib/ml/nn.ts`)
  - TinyGPT, a 106k-parameter character model trained offline on original stories. It has a
    real induction head. (`lib/ml/gpt.ts`)
  - a tiny CNN (9.6 KB) and BPE
- **Kits:** NetworkDiagram, DecisionBoundary, Dataset2D, TrainingCurve, GridWorld, SearchTree,
  LatentGrid, TokenStrip, AttentionMatrix, NextTokenBars, TinyGPTPlayground and LiveLLM.
- **Free LLMs:** a Worker route `/api/*` serving Workers AI (Google Gemma 4, NVIDIA Nemotron 3,
  bge-m3, Llama Guard) with Groq as a fallback.
  - Safety: Turnstile, rate limits, a daily neuron budget, and PII stripping.
  - Ask Dot answers by preset buttons only on kids' levels.
  - Recorded fixtures keep everything working offline.
- New paths: Road to Transformers, Road to LLMs, Road to Diffusion, Road to RL, and AI for Kids.


## 1.1.0 — Learning loop & graphics — 2026-10-18

Plan and research: `docs/IMPROVEMENT-PLAN.md`.
- **Review** (`/review`): all 698 lesson exercises extracted at build time; Leitner spaced
  repetition (1/2/4/8/16 days), interleaved across lessons, 10 per session, "show answer".
- **Daily challenge** on `/review`, drawn from lessons you've done or can start now.
- **My progress** (`/me`): stats, "continue where you left off", ready-next lessons, level
  progress rings, 12-week activity heatmap, 19 badges (derived from progress, nothing new stored).
- Home: "Continue" bar for returning learners; generative SVG emblem per level on the level cards.
- Lesson-complete particle burst (off under reduced motion); map rings pulse on ready-next lessons.
- Playground: Fourier drawing machine (Epicycles), Lorenz attractor, Bloch sphere, plus a tool jump-nav.

## 1.0.0 — Phase 4: L9 frontier & quantum — the full curriculum — 2026-10-18

- 33 new lessons (all 215 built): Lagrangian/Hamiltonian mechanics, symplectic geometry, special
  & general relativity; quantum mechanics (kets, superposition, observables, uncertainty,
  Schrödinger, spin & the Bloch sphere, entanglement & CHSH, density matrices); quantum computing
  (gates, Deutsch–Jozsa, Grover, Shor/QFT, error correction); QFT & gauge theory (Fock space,
  path integrals, renormalization, Noether, fibre bundles); strings & quantum geometry (extra
  dimensions, T-duality, noncommutative geometry, TQFT, anyons & the Jones polynomial); modern
  frontiers (Langlands, HoTT, perfectoid spaces, Millennium problems, proof assistants, philosophy).
- 29 new visuals, incl. QuantumCircuit (≤10-qubit state-vector simulator, now in the Playground),
  BlochSphere, WavePacket (split-step Schrödinger: free, box, tunnelling), MinkowskiDiagram,
  RubberSheetGeodesics (Schwarzschild geodesics), PhaseSpaceFlow, EntangledCoins (CHSH),
  PathSum, LatticeZoom (block-spin RG), BraidAnyons (live Jones polynomial), LanglandsBridge,
  ProofStepper.
- Home page lists every lesson grouped by level; paths page drops "ready" markers and gains a
  Start button.
- Fix: Web Worker visuals (HeatGrid, FractalExplorer) failed once the offline service worker
  controlled the page — the SW now preserves Turbopack's `#params=` worker bootstrap URL.

## 0.3.0 — Phase 3: L6 discrete & computation, L7 applied, L8 pure — 2026-10-18

- 81 new lessons (182 total): logic, sets, combinatorics, graphs, number theory, Markov chains,
  computability & Gödel; ODEs, PDEs, Fourier, chaos & fractals, game & information theory, ML math;
  real & complex analysis (incl. the Riemann zeta function), groups/rings/fields & Galois theory,
  topology & knots, differential geometry, Lie theory, functional analysis, algebraic geometry,
  categories, set-theoretic foundations and proof assistants.
- 80 new visuals, incl. Epicycles (draw-your-own Fourier), FractalExplorer (Web Worker),
  HeatGrid (Web Worker), GraphNetwork (Dijkstra/MST/colouring/Euler), TuringMachineSim,
  DomainColoring, ZetaStrip, KnotDiagram, MugDonut, ParametricSurface3D, RotationGroup (belt trick),
  EllipticAdd, ProofChecker.
- Playground now has every planned tool: fractal explorer and graph/network builder added.
- Tests: 484+ unit tests; 447 Playwright tests incl. axe on all 182 lessons at 375 px + desktop.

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
