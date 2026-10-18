# Writing a MathMotion lesson

Reference lesson: `content/L4/euler/euler-formula.mdx` — copy its shape.

## File & frontmatter
Path: `content/<level>/<topic>/<id>.mdx` (level/topic/id from `content/curriculum.json`).

```yaml
---
id: pythagoras
title: "The Pythagorean Theorem"
level: L3
topic: pythagoras
summary: "One sentence hook shown under the title."
prerequisites: [triangles, exponents-roots]   # MUST equal curriculum.json "pre"
next: [coordinate-geometry, trig-identities]  # ids from curriculum.json
tags: [history]
depth: [intuition, student, rigorous]
sources:                                      # cite a standard reference for every theorem
  - "Wikipedia: Pythagorean theorem (https://en.wikipedia.org/wiki/Pythagorean_theorem)"
  - "Euclid, Elements I.47"
realWorld: "Plain-language 'Why should I care?' — a concrete real-world use."
---
```

Validate: `node scripts/check-mdx.mjs content/L3/pythagoras/pythagoras.mdx` (must print ✓).

## Structure (6-step template)
```
<Hook>  ≤15 s: a surprising visual or question. 12-year-old reading level.
<Play>  sandbox: the learner manipulates the core object.
<See>   guided: animation/morph turns intuition into notation.
<NameIt> the definition/theorem as a <LinkedFormula> (symbols colour-linked to the visual).
<Try>   3–5 exercises: mix <Exercise> (compute/predict) and visual `task`s (drag/construct).
```
"Connect" (prereqs, next, realWorld, sources) is generated from frontmatter — don't write it.

Writing rules: plain words → symbols → proofs. One idea per screen, **≤60 words of prose between
visuals**. Analogy first, then say where the analogy breaks. Never write "obviously", "trivially",
"clearly". Hook/Play at a 12-year-old level; put harder material in `<Depth level="student">` or
`<Depth level="rigorous">` (Intuition is the default view; deeper levels add blocks).

## MDX gotchas (important)
- `{` and `}` in prose start JS expressions; `<` starts a tag. **Never write raw math in prose.**
  Use `<M t="e^{i\pi}" />` (inline) or `<M display t="..." />`. Inside the `t="..."` attribute,
  backslashes are literal (single `\`).
- Inside JS expressions (`{[...]}`, `{{...}}`) strings are JS: escape backslashes (`"\\pi"`).
- `Exercise` / task `prompt`, `hint`, `explain`, `choices` accept `$inline math$`.
- Leave a blank line after an opening step tag and before its closing tag.

## Components
All are props-driven, keyboard accessible and reduced-motion aware. The table lists the
originals; every visual (including newer ones) documents its props in the comment above its
`export function` in `components/visuals/**/<Name>.tsx` and has a live demo at `/components`.
Need a new visual? Follow `docs/visual-authoring.md` — it is auto-registered.

| Component | Key props |
|---|---|
| `<Dot pose say />` | mascot line. pose: idle wave point cheer think oops |
| `<M t display />` | KaTeX math |
| `<LinkedFormula tex links />` | tag symbols as `[[id: \theta]]`; `links={{ theta: { c: 5, label: "θ — angle" } }}` (c = colour slot 1–5) |
| `<FormulaMorph frames captions />` | frames are tokens split by `" \| "`; equal tokens glide between frames. Explicit key: `"k::\\pi"` |
| `<Exercise kind="number" prompt answer tolerance hint explain unit />` | compute |
| `<Exercise kind="choice" prompt choices answer hint explain />` | predict; `answer` = index |
| `<NumberLine min max value step start mirror vertical task link />` | `start` draws hops; `mirror` shows −x; `vertical` = elevator. task value = position |
| `<UnitCircle angle units wave projections radians tan autoplay task />` | wave: none/sin/cos/both. task `{ on: "theta"\|"sin"\|"cos" }`. Links: theta(5) cos(1) sin(2) arc(3) radius(4) |
| `<Helix3D />` | 3D helix e^{iθ} with end/side/top views (2D fallback) |
| `<SeriesBuilder mode="complex" theta terms autoplay task />` | Σ(iθ)ⁿ/n! arrows. task value = number of terms. Links: terms, sum, target |
| `<SeriesBuilder mode="real" fn degree task />` | Maclaurin of sin/cos/exp. task `{ on: "degree"\|"error", fn }` (error = \|poly(2) − f(2)\|; `fn` requires that function selected). Links: f, poly |
| `<FunctionPlot exprs params view links task />` | `exprs={["a*x^2"]}`, `params={[{ name: "a", min: -3, max: 3, value: 1 }]}`, task `{ on: "a", target }`. Link ids per expr, slot = index+1 |
| `<SlopeExplorer p q task />` | two draggable integer points. task `{ on: "m"\|"b" }`. Links: m(5) b(4) rise(2) run(1) |
| `<SecantTangent expr x h view showDerivative task />` | task `{ on: "x"\|"slope"\|"h" }` (slope = central-difference derivative at x — avoid corners like \|x\| at 0). Links: secant(1) tangent(5) h(3) |
| `<RiemannSum expr a b n mode view task />` | task `{ on: "n"\|"sum"\|"error" }`. Links: area(1) dx(3) curve(accent) |
| `<ComplexPlane z w movableW task />` | task `{ on: "re"\|"im"\|"angle"\|"turns" }` (product z·w; angle in degrees). Links: z(1) w(2) zw(accent) |
| `<DotGroups count max flash />` | counting / subitizing; `flash` = flash-card game (counts as a task) |
| `<FractionPizza numerator denominator task />` | tap slices; pizza↔bar morph. task value = shaded fraction (e.g. target 0.5). Links: num(2) den(1) |
| `<PythagorasProof a b task />` | rearrangement proof. task value = c. Links: a(1) b(2) c(5) |

Colour slot 5 is the accent orange, so link accent-coloured parts (tangent, z·w, curve) with `c: 5`.

Task spec: `task={{ prompt: "Drag to −3", target: -3 }}`, or `tolerance`, or `atLeast` / `atMost`.
Expressions use mathjs syntax (`x^2/2`, `sin(x)`, `exp(x)`), `pi` for π.
