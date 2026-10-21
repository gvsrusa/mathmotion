# MathMotion AI: addendum to the agent brief (read after `docs/agent-brief.md`)

You are building part of the AI levels, L10–L15. The plan, including every lesson id, visual and
prerequisite, is in `docs/AI-PLAN.md`. Everything in `docs/agent-brief.md` still applies. This file
raises the bar.

## The bar: the best AI lesson anyone has made
The user's words were "top notch, never before ever after", and the lessons must work for **all
ages**. A curious 8-year-old should finish the Hook and Play steps thinking "whoa, I get it". A
researcher should find the Rigorous block correct and worth reading. Each lesson should beat the
best existing explainer on its topic (TF Playground, CNN or Transformer Explainer, Distill,
MLU-Explain, 3Blue1Brown). If you can't name what makes yours better, it isn't done.

## Non-negotiables for every lesson
1. **A visual treat, not a diagram.** Each lesson has one signature visual moment that is
   delightful and runs the *real* algorithm live. Examples: a network you train and watch fold
   space; a diffusion swarm that un-noises into a shape; Dot getting smarter at a gridworld. Fake
   tweening of a precomputed picture doesn't count when live computation is possible. Fall back to
   precomputed data only where the model is too big, such as LLM internals.
2. **Learner touches it within 2 seconds.** The Play step starts the algorithm working at the
   learner's hand: drag a point, draw a curve, click to add data, press train.
3. **An everyday analogy first, then where it breaks.** Examples: k-means is picking teams in the
   playground; attention is who you listen to at a noisy party; gradient descent is walking downhill
   in fog; RL is training a puppy with treats; overfitting is memorising the answers instead of
   learning the subject.
4. **A "Break it" moment.** The learner makes the method fail and sees why. Examples: XOR beats
   the perceptron; a too-high learning rate explodes; mode collapse; reward hacking; a leaky test
   set.
5. **Three depths, all real:**
   - **Intuition** (default view): words a child knows, Dot, analogy, the visual. At most
     pre-algebra symbols.
   - **Student**: the formulas as a `<LinkedFormula>` coloured to match the visual, plus a short
     derivation.
   - **Rigorous**: university or paper level, covering assumptions, theorems or bounds, complexity
     and what is still open.
6. **Exercises for every age.** Of the 3–5 exercises, at least one is a kid-level prediction ("what
   will happen if…?"), one is a visual task done on the live visual, and one is computational. Every
   number is verified with node.
7. **Cite the original paper** in `sources`, for example "Vaswani et al. 2017, Attention Is All You
   Need (https://arxiv.org/abs/1706.03762)", plus one accessible reference.
8. **Honest about modern practice.** Say what is used today and what is historical, such as
   sigmoid → ReLU/GELU or LSTM → transformer.

## Shared ML building blocks (from package P5-0 and P5-gpt; reuse them)
- `lib/ml/nn.ts`: a tiny MLP covering forward, backprop, SGD/momentum/Adam, L1/L2 and dropout,
  plus seeded RNG and dataset generators. Train inside a Web Worker.
- `lib/ml/gpt.ts` and `public/ml/`: a tiny char-level GPT. Its forward pass returns attention,
  logits, the KV cache and the residual stream. Weights are float16, at most 1 MB.
- `components/visuals/ai/*`: the kits listed in `docs/AI-PLAN.md`:
  - Dataset2D, DecisionBoundary, NetworkDiagram, TrainingCurve, GridWorld, SearchTree
  - AttentionMatrix, TokenStrip, LatentGrid

  Check `/components` and read each kit's doc comment before building something new. Extend a kit
  backward-compatibly before duplicating it.
- Put your own visuals in `components/visuals/ai/<track>/` with specific names, and put their math
  in `lib/ml/<track>.ts` with Vitest tests.

## Budgets (checked in review)
- Lesson JS: ≤ 200 KB gzipped beyond the shared chunks.
- Data or weights per lesson: ≤ 1 MB, binary.
- No GIFs and no video files.
- Live training: ≥ 30 fps at 375 px on a mid-range phone, worker step ≤ 8 ms.
- SVG: ≤ 1,500 nodes per visual; use canvas above that.
- Reduced motion: show a meaningful static key frame plus a step button.

## Licences
- You may adapt MIT or Apache code from TF Playground, Poloclub (CNN, Transformer and Diffusion
  Explainer, GAN Lab), bbycroft llm-viz, ConvNetJS or micrograd. Credit it in a file-header
  comment and in the lesson `sources`.
- Never copy MLU-Explain or d2l prose (CC-BY-SA). Write everything yourself.

## AI kits (P5-0): props, tasks, link ids
All live in `components/visuals/ai/`; full prop docs are in each file's doc comment and on `/components`.
Points live in the plane [−1, 1]²; class colours are 0 blue (`--link-1`), 1 orange (`--accent`), 2 green,
3 pink, 4 yellow. Data presets (`lib/ml/nn.ts` `makeDataset`): circle, rings, xor, spiral, moons, gauss,
blobs, linear. Everything is serialisable, so it can be set from MDX.

| Kit | Key props | `task.on` | Link ids (slot) |
|---|---|---|---|
| `Dataset2D` | `preset`, `presets`, `points`, `n`, `noise`, `classes`, `seed`, `fixed` | count, orange, blue, balance, spread | class-a (1), class-b (5), data (2) |
| `DecisionBoundary` | `model` "mlp" \| "knn" \| "linear"; mlp: `hidden`, `activation`, `lr`, `optimizer`, `features`, `l1`, `l2`, `dropout`, `autoplay`; knn: `k`; linear: `w`, `b`; data: `preset`, `presets`, `points`, `n`, `noise`, `seed`, `classes`, `testFraction`, `editable`; `controls` (preset, noise, lr, activation, k, weights, regularization, tool, test) | accuracy, testAccuracy, loss, testLoss, epoch, k, w1, w2, b, points | boundary (5), class-a (1), class-b (5), loss (3), weights (2) |
| `NetworkDiagram` | `hidden`, `features`, `featureOptions`, `activation`, `lr`, `optimizer`, `regularization` none\|l1\|l2, `rate`, `dropout`, `batch`, `preset`, `presets`, `points`, `noise`, `n`, `seed`, `testFraction`, `autoplay`, `locked`, `thumb` | epoch, loss, testLoss, accuracy, testAccuracy, layers, neurons, params, features | weights (edges), neurons (2), output (5), inputs (1), loss (3) |
| `TrainingCurve` | static: `series` [{name, values, slot, dashed}] or `train`/`test`, `every`, `marks`, `yLabel`; live: `live`, `preset`, `n`, `noise`, `hidden`, `activation`, `lr`, `optimizer`, `l2`, `dropout`, `testFraction`, `seed`; `metric` loss\|accuracy\|both, `logY` | epoch, cursor, train, test, gap, bestEpoch, testAccuracy | train (5), test (1), gap (4), epoch (3), best (2) |
| `GridWorld` | `map` rows or preset (classic, cliff, maze, treats, open; legend `.` `#` `S` `G` `X` pit, `C` cliff, `*` treat), `algorithm` value-iteration\|q-learning\|sarsa\|manual, `algorithms`, `rewards` {goal, pit, cliff, bonus, step}, `gamma`, `slip`, `epsilon`, `alpha`, `seed`, `showValues`, `showPolicy`, `showNumbers`, `editable`, `sliders` | sweeps, episodes, startValue, return, pathLength, walls, reward, steps | value (5), policy (2), reward (3), gamma (1), agent (4) |
| `SearchTree` | `trace` (TraceEvent[]: add/frontier/expand/value/prune/path), or maze: `maze` rows or preset (small, open, terrain, trap), `algorithm` bfs\|dfs\|ucs\|greedy\|astar, `algorithms`; or game: `board` (9 chars or midgame/sharp/endgame), `alphaBeta`, `compare`; `start` | step, expanded, frontier, nodes, pruned, pathLength, value, cost | frontier (5), expanded (1), value (2), pruned (4), path (3) |
| `LatentGrid` | `decoder` {kind: shape\|digit\|face\|wave, corners?}, `extent`, `cells`, `cursor`, `prior`, `points` [{x, y, label, cls}], `axes`, `tools`, `seed` | z1, z2, radius, nearest, samples | latent (5), decoded (2), prior (1), grid (3), path (4) |

Shared code: `lib/ml/nn.ts` (MLP, datasets, k-NN, grid evaluation), `lib/ml/trainer.ts` (training engine and
snapshots), `components/visuals/ai/useTrainer.ts` + `trainer.worker.ts` (Web Worker training at ~30 Hz; Play,
Step, Reset; reduced motion jumps 100 epochs), `lib/ml/rl.ts` (gridworld MDPs, value and policy iteration,
Q-learning, SARSA), `lib/ml/search.ts` (BFS/DFS/UCS/greedy/A*, minimax and alpha-beta, trace replay),
`lib/ml/latent.ts` (toy decoders), `components/visuals/ai/aiKit.tsx` (Heatmap, PlanePoints, contourPath, Spark,
Pills, class colours). To build a lesson-specific visual on top of the trainer: `const tr = useTrainer(config,
{ train, test })`, then read `tr.snap.grid` (50×50), `tr.snap.maps` (per-neuron maps), `tr.snap.history`.
