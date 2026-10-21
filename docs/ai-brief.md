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

## Transformer kits (package P5-gpt)
All four live in `components/visuals/ai/`, share `gptKit.tsx` (hooks, colours, token hover) and run
the real TinyGPT from `lib/ml/gpt.ts`. **Fixed colour slots in every kit:** Q = `--link-1` blue,
K = `--link-2` green, V = `--link-3` yellow, attention weights / outputs / residual stream = accent
(slot 5), position = `--link-4` pink. Hovering a token anywhere sets link id `tok:<position>`
(lesson context), so a `TokenStrip` and an `AttentionMatrix` on the same page light up together.

### The model: TinyGPT
- Char-level, 33 tokens (`\n !",.:?` + a–z minus q), 2 layers × 4 heads, d = 64, MLP 256, ctx 64,
  learned positions, tied unembedding: **106,304 weights, 212 KB float16** (`public/ml/tinygpt.bin`,
  config + report in `tinygpt.json`, canned forward passes in `tinygpt-examples.json`).
- Trained by `scripts/ml/train-gpt.mjs` (hand-derived backprop, AdamW, worker threads,
  12 cores; 14,000 steps, ~30 min on a busy machine) on `scripts/ml/make-corpus.mjs`: a seeded grammar of original mini-stories (invented
  names, animals, colours, counting, echo and secret-code games). Retrain: `node scripts/ml/train-gpt.mjs`;
  `--gradcheck` verifies the backward pass. Head report, samples and loss curve: `tinygpt.json`.
- **What the heads learned** (measured on fresh "secret code" text the model never saw):
  **L2·H3 (`layer 1, head 2`) is an induction head**: on the second copy of an invented word it
  attends to the character that followed the first copy (score 0.37; e.g. in "bilo … bilo" the
  second b→i, i→l, l→o all point 29 back). **L1·H4 (`layer 0, head 3`) is the best
  previous-token head** (0.38 of its attention on t−1, the rest on t−2…t−3); together they form the
  copy circuit — the model repeats a never-seen two-word code with 88% next-char accuracy. The
  other heads are mixed / positional. Kits tag them `copy` and `prev`.
- Load it with `loadTinyGPT()` / `loadGptExamples()` from `lib/ml/loadGpt.ts` (cached promises, base
  path aware; the service worker does not precache `public/ml/`), or `useTinyGPT(enabled)` /
  `useGptExamples()` from `components/visuals/ai/gptKit.tsx`.

### `lib/ml/gpt.ts` API (pure, dependency-free, Vitest-covered)
- `forward(model, tokens, { causal?, ablate? }) → Trace`: `tokEmb/posEmb/embed [T][d]`, `mask[q][k]`,
  per layer `residIn, ln1, heads[h].{q,k,v,scores,weights,out}, attnOut, residMid, ln2, mlpPre,
  mlpAct, mlpOut, residOut`, then `lnf, logits, probs`. `scores` are q·k/√dₕ before the mask;
  `weights` after mask + softmax. `ablate: ["0.2"]` zeroes layer 0 head 2. `causal: false` = BERT-style.
- `createCache / step(model, token, cache) / prefill(model, tokens)`: incremental decoding with an
  exposed `KVCache` (`k[layer][head][pos]`, post-RoPE). Identical to `forward` (tested).
- Sampling: `samplingDistribution(logits, { temperature, topK, topP }) → { raw, tempered, probs, kept }`,
  `sample`, `sampleIndex`, `applyTopK`, `applyTopP`, `rank`, `generate(model, prompt, n, { seed, … })`
  (seeded, sliding window past ctx), `beamSearch(model, prompt, width, steps) → { beams, history }`.
- Building blocks: `softmax(x, T)`, `layerNorm`, `gelu`, `linear`, `rope(x, pos)`, `causalMask(T)`,
  `prevTokenScore(weights)`, `inductionScore(weights, n)`, `randomGPT(config, seed)`, `fromFlat`,
  `paramSpec`, float16 `floatToHalf / halfToFloat / decodeHalf`, `encodeChars / decodeTokens`.
- `lib/ml/bpe.ts`: `trainBPE(text, merges) → { vocab, merges[{a,b,token,count}] }`,
  `encodeBPE(model, text) → { ids, tokens, chars, trace[{merge, rank, tokens}] }`, `decodeBPE`,
  `preTokenize` (GPT-2 style: a word keeps its leading space).

### TokenStrip
Text → token chips with ids (same id → same tint). `mode: "char"` (TinyGPT vocabulary; "–" =
dropped) or `"bpe"` (trains merges live on `train` or the text; merge slider, Play, +1 merge; the
fused pair glows accent and the caption names the rule and its count). Props: `text, mode, train,
merges (24), step (number | "end"), editable, ids, autoplay, title, task`. Task `on`: `"tokens"`
(count, default), `"step"` (merges applied), `"chars"`, `"ratio"` (chars per token, 2 dp).
Links: `tok:<i>`.

### AttentionMatrix
Layer/head picker (heads tagged `prev` / `copy` from the trainer's report), query slider + click +
arrow keys on the heatmap, causal-mask toggle, editable prompt. Panels: ribbons from the query
(blue) to every key (green), width = weight; query × key heatmap (canvas; hatched = masked
future); Q·K table for the top keys (q, k vectors, q·k/√dₕ, softmax bar, v) and the output Σ w·v.
Paints from canned data first, then switches to the live model. Props: `prompt, layer, head, query,
causal (true), maskToggle, live (true), editable, view ("all" | "heatmap" | "ribbons"), title, task`.
Task `on`: `"query"`, `"argmax"` (key position with the largest weight), `"weight"` (that weight,
2 dp), `"layer"`, `"head"`, `"causal"` (1/0). Links: `q` 1, `k` 2, `v` 3, `attn` 5, `tok:<i>`.

### NextTokenBars
Top next-character bars: outline = raw softmax, solid accent = what is sampled after temperature,
top-k, top-p; cut tokens are struck through. Sample next (seeded), Play (streams up to 160 chars),
Reset, editable prompt. Props: `prompt ("once there was a "), temperature (1), topK (0 = off),
topP (1 = off), bars (10), knobs (which sliders), seed, title, task`. Task `on`: `"kept"` (tokens
left, default), `"top"` (largest sampled probability, 2 dp), `"temperature"`, `"topK"`, `"topP"`,
`"generated"`. Links: `logits` 1, `temperature` 3, `cut` 4, `probs` 5.

### TinyGPTPlayground (flagship)
Prompt in, then "Next token" / Play: a pulse carries each new character along the residual stream
(orange band) through embed → L1 attention → L1 MLP → L2 attention → L2 MLP → logits; each block
draws its real numbers (embedding strips, 4 mini attention maps, 16×16 neuron grid, top-5 bars),
8×8 residual snapshots sit between blocks, and the KV-cache grid gains one K/V column per token
(window slides at 64). Click a block or a stage button for the detail panel; click a character to
inspect that position. Canvas (horizontal ≥ 600 px, vertical on phones). Props: `mode
("full" | "embed" | "attention" | "mlp" | "logits" | "kvcache"; sets the first panel), prompt,
temperature (0.8), seed, speed (tokens/s, 2.5), title, task`. Task `on`: `"generated"` (default),
`"cache"` (cache length), `"stage"` (0 embed … 4 kvcache), `"position"`. Links: `resid`, `attn`,
`probs`, `kv`, `tok:<i>`.

Credits (file headers + lesson sources): Poloclub Transformer Explainer (MIT), bbycroft llm-viz
(MIT); code written from scratch.

## Live LLM kits (P5-llm)
Real model output in lessons, free, safe for kids, and still working offline. Design: `docs/AI-PLAN.md`
"Free LLMs". Everything ships behind the build flag `NEXT_PUBLIC_LLM=1`; without it (and offline, or when
the Worker API is absent, e.g. `npm start`) both components play **recordings** from `public/ml/fixtures/`
and show a "Recorded" badge instead of "Live".

| Piece | What it is |
|---|---|
| `<AskDot />` (MDX, `components/lesson/AskDot.tsx`) | Dot answers questions about *this* lesson. Props: `chips` (ids from `ASK_PROMPTS`: simple, analogy, why, example, quiz, stuck; default simple, analogy, why, quiz), `age` (kid/teen/adult; default follows the depth toggle), `lesson` (default from the URL). L0–L4 and kids-tagged lessons get chips only; others also get a free-text box. Shows the lesson as its source and an "AI can be wrong" note. Hidden when the flag is off and the lesson has no recordings. |
| `LiveLLM` (visual, `components/visuals/ai/llm/LiveLLM.tsx`) | A prompt is continued by a real model; each generated token is a button showing the top-5 next-token probabilities, re-weighted live by the temperature slider; Generate / Sample again (seeds 0–4) / Compare 3 models (Google Gemma 4, NVIDIA Nemotron 3, OpenAI gpt-oss-20b via Groq). Props: `prompts`, `prompt`, `models`, `model`, `temperature`, `compare`, `freeText`, `lesson`, `task` (`on`: temperature, entropy, topProb, tokens, compared). Link ids: `prob` (5), `temperature` (1), `token` (2). |
| `lib/llm/shared.ts` | The contract: models, `ASK_PROMPTS`, `KIT_PROMPTS`, limits, validation, PII strip, Dot's system prompt, log-prob parsing, `reweight`, `entropyBits`. |
| `lib/llm/client.ts` | `askDot`, `kitGenerate`, `kitCompare`, `embed` (bge-m3, live only): timeout, lazy Turnstile, fixture fallback (`Outcome` = live / recorded / none). |
| `lib/llm/server.ts` + `worker/index.ts` | The Worker: `/api/llm`, `/api/compare`, `/api/embed`, `/api/session`, `/api/status`. |

**Using them in a lesson package** (sampling-decoding, prompting-icl, chain-of-thought, rag, agents):
- Canned prompts only exist if they are in `KIT_PROMPTS` (the server refuses anything else). Already there:
  `cat`, `robot`, `capital`, `colour`, `sum`, `fewshot` (in-context learning), `direct` vs `cot`
  (chain-of-thought: answer only vs step by step on the same sheep problem). To add one: add an
  entry (`label`, `text`, `maxTokens` ≤ 300), then run `npm run ml:fixtures -- --only kit` (records only the
  missing keys; ~10 neurons each) and commit the updated `public/ml/fixtures/kit.json`.
- `<LiveLLM prompts={["fewshot", "cat"]} temperature={0.7} task={{ on: "temperature", atLeast: 1.5, prompt: "Heat it up until the bars level out" }} />`
- Ask Dot recordings: add the lesson id to `ASK_LESSONS` in `scripts/ml/record-fixtures.mjs`, run
  `npm run ml:fixtures -- --only askdot`.
- Free text (`freeText`, the Ask Dot box, `/api/embed`) only works on L5+ lessons without the `kids` tag.
- Log-probs are what the provider returns *after* temperature scaling; recordings use T = 1 and the
  bars re-weight with p ∝ exp(log p · T₀ / T) over the top 5 shown, which is an approximation (say so in
  Rigorous blocks). gpt-oss via Groq returns no log-probs, so it shows text only.
- Never write prompts that ask for personal details. Everything is moderated by Llama Guard both ways.

**Local dev with the API:** `npm run build` (with `NEXT_PUBLIC_LLM=1` to see live mode), then create a
gitignored `.dev.vars` with `TURNSTILE_SECRET=1x0000000000000000000000000000000AA` and `LLM_ENABLED=1`
(Cloudflare's always-pass test secret; the client uses the matching test sitekey off the production
host) and run `npm run worker:dev`. Workers AI runs remotely on the account even in local dev (it spends
real neurons). Durable Objects do not run under `wrangler dev --remote`. Add `GROQ_API_KEY=…` to
`.dev.vars` to exercise the Groq fallback locally.
