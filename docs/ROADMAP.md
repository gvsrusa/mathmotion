# MathMotion — status, plan & how to continue

_Last updated: 2026-10-21 (2.0.0). Phase 5 (AI) plan and status: `docs/AI-PLAN.md`. Source spec: `~/Desktop/math-visual-website-prompt.md` (the original
brief; §8 defines Phases 1–4)._

## Quality audit (2026-10-18, after 1.1.0)
Every lesson and feature reviewed in a real browser and fixed: see `docs/audit/SUMMARY.md`
(215 lessons: 17 good, 198 fixed, 0 open). Re-run the sweeps any time with
`scripts/audit/{interact,app,readability,links}.mjs`.

## Status at a glance

| Phase | Scope | Status |
|---|---|---|
| 1 MVP | scaffold, design system, mascot, core visuals, Knowledge Map (all 215 nodes), 12 lessons | ✅ done |
| 2 | rest of L0–L4, L5 linear algebra, L6 probability & statistics (89 lessons) + playground tools | ✅ done, tested, pushed |
| 3 | L6 discrete/logic/computation, L7 applied, L8 pure (81 lessons) | ✅ done, tested (447 e2e incl. per-lesson axe), pushed |
| 1.1 | review (spaced repetition), daily challenge, progress page, badges, level emblems, 3 playground tools — see `docs/IMPROVEMENT-PLAN.md` | ✅ done on branch `v1.1-features` |
| 4 | L9 frontier & quantum (33 lessons) + quantum circuit simulator + paths polish | ✅ done, tested (523 e2e incl. per-lesson axe on all 215), pushed — 1.0.0 |
| 5 | AI levels L10–L15 (142 lessons) + ML core, TinyGPT, AI kits, free-LLM Worker (`docs/AI-PLAN.md`) | ✅ done, tested, pushed — 2.0.0 |

Built lessons are whatever MDX exists under `content/` (`npm run gen` prints the count).
Total nodes: 357 (215 math + 142 AI).

### Phase 3 packages (all merged; branches and worktrees removed)

| Pkg | Lessons | Status |
|---|---|---|
| p3-a | logic, proofs, induction, set-theory, relations-functions, cardinality, permutations-combinations, pascals-triangle, pigeonhole | ✅ merged |
| p3-b | graphs, trees-coloring, shortest-paths, markov-chains, random-walks, modular-arithmetic, euclid-algorithm, prime-distribution, fermat-rsa (+ generic **GraphNetwork**, now in Playground) | ✅ merged |
| p3-c | algorithms-complexity, boolean-algebra, automata, turing-machines, godel-incompleteness | ✅ merged |
| p3-d | slope-fields, growth-models, harmonic-oscillator, phase-portraits, stability, lotka-volterra, sir-model, numerical-methods, gradient-descent, linear-programming | ✅ merged |
| p3-e | heat-equation, wave-equation, laplace-equation, separation-of-variables, fourier-series (**Epicycles**), fourier-transform, laplace-transform | ✅ merged |
| p3-f | logistic-map, lorenz-attractor, mandelbrot-julia (**FractalExplorer**, now in Playground), game-theory, information-theory, loss-surfaces, backpropagation, convolution | ✅ merged |
| p3-g | sequences-completeness, compactness, uniform-convergence, measure-lebesgue, holomorphic-maps, cauchy-integral, residues, riemann-zeta | ✅ merged |
| p3-h | groups, rings-fields, finite-fields, galois-theory, open-sets-continuity, homeomorphism, mobius-klein, fundamental-group, knot-theory | ✅ merged |
| p3-i | curves-surfaces, theorema-egregium, manifolds, geodesics-connections, representation-theory, lie-groups, banach-hilbert, operators-spectra (+ generic **ParametricSurface3D**) | ✅ merged |
| p3-j | varieties, elliptic-curves, algebraic-number-theory, analytic-number-theory, categories, zfc-ordinals, axiom-of-choice, model-proof-type-theory | ✅ merged |

⏳ = an agent was working on it when this was written. On resume, check each branch:
`git log main..p3-x --oneline` — if it has a commit, the package finished: merge it. If not,
inspect the worktree (`git -C /Users/gvsrusa/PWA/mm-wt/p3-x status`): uncommitted work may be
partial — either finish it or re-run the package (prompts below).

### Phase 4 packages (all merged; branches and worktrees removed)

| Pkg | Lessons | Status |
|---|---|---|
| p4-a | lagrangian-hamiltonian, symplectic-geometry, special-relativity, general-relativity | ✅ merged |
| p4-b | complex-vector-spaces, wavefunctions-superposition, operators-observables, uncertainty, schrodinger-equation (+ **WavePacket**) | ✅ merged |
| p4-c | spin-bloch (**BlochSphere**), entanglement, density-matrices | ✅ merged |
| p4-d | qubits-gates, deutsch-jozsa, grover, shor-qft, quantum-error-correction (+ **QuantumCircuit** → Playground) | ✅ merged |
| p4-e | fields-fock-space, path-integrals-feynman, renormalization, noether-theorem, gauge-fiber-bundles | ✅ merged |
| p4-f | extra-dimensions, dualities-susy, noncommutative-geometry, tqft-quantum-groups, anyons-jones | ✅ merged |
| p4-g | langlands, homotopy-type-theory, condensed-perfectoid, millennium-problems, proof-assistants-ai, philosophy-of-math | ✅ merged |

Note: schrodinger-equation moved from p4-c to p4-b (it needs WavePacket).

## How to resume (step by step)

1. `cd /Users/gvsrusa/PWA/mathmotion && git pull` (main is the source of truth on GitHub:
   `gvsrusa/mathmotion`, private).
2. ~~Finish Phase 3~~ (done) — kept for reference
   - For each unfinished package, (re)create a worktree if missing:
     `git worktree add ../mm-wt/p3-x -b p3-x main && cp -cR node_modules ../mm-wt/p3-x/node_modules`
   - Launch one agent per package with the prompt pattern below (they run in parallel; each has
     its own PORT, 44xx).
   - Merge each finished branch: `git merge --no-ff p3-x`.
3. ~~Phase 3 gate~~ (passed) — the same gate applies to Phase 4:
   - Add Playground tools: **FractalExplorer** (p3-f) and **GraphNetwork** (p3-b) into
     `components/ui/PlaygroundTools.tsx`; remove them from the `SOON` list in
     `app/playground/page.tsx`.
   - Add one lesson per package to `ROUTES` in `tests/e2e/site.spec.ts`.
   - `npm test && npm run check:content && npx eslint . && npm run build && npx playwright test`
     — all green (per-lesson axe runs on every built lesson at 375 px and desktop).
   - Browser review: `npx serve out -l 4500` then `node scripts/shot.mjs <url> <png> 1280|375 --full`
     on a sample of new lessons; read the PNGs; fix issues.
   - CHANGELOG entry (0.3.0), commit, push, remove worktrees
     (`git worktree remove --force ../mm-wt/p3-x && git branch -D p3-x`).
4. **Phase 4** — L9 (33 lessons). Suggested packages:
   - p4-a classical & relativity: lagrangian-hamiltonian, symplectic-geometry, special-relativity
     (Minkowski diagram + Lorentz boost slider), general-relativity (rubber sheet → geodesics).
   - p4-b quantum mechanics I: complex-vector-spaces, wavefunctions-superposition,
     operators-observables, uncertainty (+ **WavePacket**: free packet, particle in a box,
     tunnelling — split-step/Crank–Nicolson in a Web Worker).
   - p4-c quantum mechanics II: schrodinger-equation, spin-bloch (**BlochSphere**, r3f, gate
     buttons), entanglement, density-matrices.
   - p4-d quantum computing: qubits-gates, deutsch-jozsa, grover, shor-qft,
     quantum-error-correction (+ **QuantumCircuit**: ≤10-qubit state-vector simulator in
     `lib/math/quantum.ts` with unit tests — Bell/GHZ/DJ/Grover/QFT presets; drag gates onto wires;
     amplitude & probability bars). Add it to the Playground.
   - p4-e QFT & gauge: fields-fock-space, path-integrals-feynman, renormalization,
     noether-theorem, gauge-fiber-bundles.
   - p4-f strings & quantum geometry: extra-dimensions, dualities-susy, noncommutative-geometry,
     tqft-quantum-groups, anyons-jones.
   - p4-g modern frontiers: langlands, homotopy-type-theory, condensed-perfectoid,
     millennium-problems, proof-assistants-ai, philosophy-of-math.
   Then the same gate as Phase 3, plus: ~~paths page polish~~, ~~home page grouped by level~~,
   ~~README/CHANGELOG 1.0.0~~ (all done). Still open: final Lighthouse run, optional Vercel deploy.

### Agent prompt pattern (used for every package)
```
Read /Users/gvsrusa/PWA/mathmotion/docs/agent-brief.md first and follow it exactly.
Worktree: /Users/gvsrusa/PWA/mm-wt/<pkg> (branch <pkg>). PORT=<44xx>. Package: "<pkg> <name>".
Lessons (<level>): <ids…>
Visuals (components/visuals/<area>/): <Name> (<what it shows>), …  — names listed are yours.
Math in lib/math/<area>.ts with tests (<key checks>).
```
(`docs/agent-brief.md` is the full agent brief: required reading, build/verify commands with
PORT/ONLY, screenshot review, rules about shared files, commit instructions.)

## Architecture cheatsheet
- Next.js 16 static export (`output: "export"`), Tailwind v4, TypeScript.
- `content/curriculum.json` = all 215 nodes + prerequisites (single source of the map).
  Lesson MDX at `content/<level>/<topic>/<id>.mdx`; frontmatter prerequisites must equal it
  (`npm run check:content`).
- Visuals auto-register: `components/visuals/**/<Name>.tsx` with `// @visual ssr|view` on line 2,
  `export function <Name>`, `export const demo`. `scripts/gen.mjs` writes the (gitignored)
  registry, demos, built-lesson list; it runs before dev/build/test.
- Docs: `docs/lesson-authoring.md` (lesson format), `docs/visual-authoring.md` (visual contract),
  `docs/agent-brief.md` (parallel-agent workflow).
- Offline: `scripts/build-sw.mjs` precaches the app shell; lessons cache on visit or via the
  footer's "Save all lessons for offline".
- Tests: Vitest (`tests/unit`), Playwright + axe (`tests/e2e`, `PORT=… ONLY=id1,id2`).

## Known gaps / ideas
- Lighthouse mobile perf: home ~93, map ~97, lessons ~89–91, playground ~71 (mathjs/three).
- Some visuals have SVG labels around 10–12 px on phones.
- A few tasks check only the final value (noted in agent reports); fine for now.
- Lesson prose is English only (UI strings are in `locales/en.json`).
