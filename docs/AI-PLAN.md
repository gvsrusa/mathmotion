# MathMotion AI: plan for the machine learning, deep learning and AI levels

_Drafted 2026-10-21. Approved by the user on 2026-10-21._

## Intent
Teach all of ML, deep learning and AI the way the math is taught: every lesson is built around a
live visual and follows the same 6 steps, Hook → Play → See → Name it → Try → Connect. The new
lessons reuse the math lessons that already exist as prerequisites. For example, `gradient-descent`,
`conditional-bayes`, `svd`, `information-theory` and `markov-chains` feed directly into ML lessons.

## Research summary
**Curriculum sources:** cross-referenced syllabi from Stanford CS229, CS231n, CS224n, CS236 and
CS234, Google's ML Crash Course, d2l.ai, fast.ai, Bishop, Goodfellow, Prince's UDL, Sutton & Barto,
and Russell & Norvig (AIMA).

**Existing interactive sites (inspected with REA plus the source of each repo):**

| Site | Stack | Model | License | Use for |
|---|---|---|---|---|
| TensorFlow Playground | TypeScript + D3, hand-written MLP (~400 lines) | trained live, no weights | Apache-2.0 | MLP, activations, regularization |
| CNN Explainer | Svelte + TF.js | Tiny-VGG, 80 KB | MIT | CNN lessons |
| Transformer Explainer | Svelte + onnxruntime-web | GPT-2, 626 MB, desktop only, precomputed fallback | MIT | attention, sampling |
| bbycroft LLM viz | **Next.js static export** + raw WebGL2 | nano-GPT, ~470 KB | MIT | LLM walkthrough |
| Diffusion Explainer | D3 | none: everything is precomputed images | MIT | diffusion |
| GAN Lab | Polymer + TF.js | small MLPs trained live | Apache-2.0 | GANs |
| MLU-Explain | Svelte + D3 scrollytelling | tiny JS | prose CC-BY-SA, code MIT-0 | T1–T2 ideas only; do not copy the prose |
| Distill | D3, explorable equations | hand-written JS | CC-BY | momentum, t-SNE, GNN |

**Lessons that transfer:**
- Live models stay tiny: a hand-written MLP, Tiny-VGG at 80 KB, nano-GPT under 0.5 MB.
- Anything big is precomputed lookup data.
- None of these sites handle reduced motion or screen readers, so MathMotion's existing
  accessibility rules already put it ahead.

**Gaps where no good interactive explainer exists:**
- MoE, RLHF/DPO, scaling laws, KV cache, LoRA, RoPE
- flow matching, VAEs, variational inference
- policy gradients and PPO, MCTS
- CSP, SAT and planning
- superposition and sparse autoencoders
- RAG and vector search, agents

These gaps are where MathMotion can lead.

## Where the lessons go
The existing `ml-math` lessons (loss-surfaces, backpropagation, convolution) stay in L7 and act as
the bridge into the new levels. Six new levels, L10–L15, are added. This needs the `LevelId` union
in `lib/curriculum.ts` extended, plus 6 new emblems in `components/ui/Emblem.tsx`.

| Level | Title | Tracks | Lessons |
|---|---|---|---|
| L10 | Classical AI | T11: search, games, CSP, logic, planning | 12 |
| L11 | Machine Learning | T1 foundations, T2 supervised, T3 unsupervised and probabilistic | 35 |
| L12 | Neural Networks | T4 core, T5 optimization and training | 20 |
| L13 | Vision & Language | T6 vision, T7 sequences and transformers | 24 |
| L14 | Large Language Models | T8 | 16 |
| L15 | Generative, RL & Safety | T9 generative, T10 RL, T12 graphs, interpretability and safety | 35 |
| | **Total** | | **142** (includes 10 overview/bridge lessons, see below) |

The full 132-lesson table, with id, title, signature visual and prerequisites for each lesson, is
in the research report in the Appendix. The other ~10 are short "track overview" lessons, one per
track, each with a map visual. Including them is optional.

New learning paths for `content/paths.json`:
- Road to Transformers (target: transformer-block)
- Road to LLMs (target: rlhf)
- Road to Diffusion (target: diffusion)
- Road to RL (target: actor-critic-ppo)
- AI for Kids, built from intelligent-agents, k-means, decision-trees and perceptron at Hook depth

## Visual technology (my call; overridable)
1. **No TF.js and no ONNX.** A hand-written network core goes in `lib/ml/nn.ts`, about 400 lines
   of TypeScript in the style of the Playground: forward pass, backprop, Adam, L1/L2. It runs
   inside a Web Worker, posts `Float32Array` snapshots, and is covered by Vitest tests.
2. **Shared kits are built first, in package A0.** Most lessons are configurations of one of these:
   - `Dataset2D`: draggable points with presets for rings, spirals, XOR and moons.
   - `DecisionBoundary`: a 50×50 canvas heatmap scaled up with CSS.
   - `NetworkDiagram`: a Playground-style view where each neuron shows a thumbnail of its output.
   - `AttentionMatrix` and `TokenStrip`: Q/K/V ribbons using fixed colour slots.
   - `GridWorld`: for MDPs, Q-learning and alignment lessons.
   - `SearchTree` and `MazeSearch`: for BFS, A*, minimax and MCTS.
   - `LatentGrid`: for VAEs and embeddings.
   - `TrainingCurve`: shared loss and accuracy charts.
3. **The LLM lessons use precomputed data** in the style of Transformer Explainer. A tiny
   char-level nano-GPT, at most 1 MB of float16 weights, is trained offline by a script in
   `scripts/ml/`. Its forward pass runs in the browser. It produces the real attention patterns,
   KV cache contents and sampling distributions the lessons show.
4. **3D** uses the existing R3F setup with `frameloop="demand"` and instanced cells. The
   bbycroft-style walkthrough is `llm-walkthrough`, with a 2D fallback.
5. **Budgets, enforced in review:**
   - Lesson JS ≤ 200 KB gzipped.
   - Weights or data per lesson ≤ 1 MB.
   - No GIFs.
   - At least 30 fps on a mid-range phone.
   - At most 1,500 SVG nodes per visual; switch to canvas above that.
6. **Licences:** adapting MIT or Apache code is allowed, with attribution in the file header and
   in the lesson `sources`. CC-BY-SA prose (MLU-Explain, d2l) is never copied; only the ideas are
   re-derived.

## How the work gets done
This follows the same package and worktree workflow as Phase 3 and 4 (see `docs/ROADMAP.md` and
`docs/agent-brief.md`):
- **P5-0 kits:** curriculum.json entries for all lessons, the LevelId extension and emblems,
  `lib/ml/nn.ts` with its tests, and the shared kits above. Every other package depends on this one.
- **P5-a to P5-x:** about 24 packages of roughly 6 lessons each, grouped by track, built in
  parallel worktrees.
- **Order:** L11 → L12 → L10 → L13 → L14 → L15, because the transformer and LLM lessons depend on
  the neural-network kits.
- **Gate for each package:** gen, tsc, eslint, vitest, check-mdx, build, and Playwright with axe on
  desktop and 375 px. Screenshots of every lesson are reviewed.
- **Final step:** an audit sweep (`scripts/audit/*`), then the ROADMAP and README are updated.

## Free LLMs (researched 2026-10-21)
The full report, with sources, is in the session notes. Summary:

**Ruled out by their terms of service:**
- **NVIDIA build.nvidia.com:** the trial terms forbid production use, and they also forbid using
  its generated content in production.
- **Google Gemini API:** the terms forbid any site likely to be used by under-18s.
- **GitHub Models:** retired.

**Primary: Cloudflare Workers AI.** It's called through an `env.AI` binding on the existing Worker,
so it needs no key and no CORS.
- The free allowance is 10k neurons/day, roughly 500–800 moderated tutor replies.
- `@cf/google/gemma-4-26b-a4b-it` supports `top_logprobs` (0–20), tools and vision. It is used
  for the real sampling, prompting, chain-of-thought and agent demos and for Ask Dot.
- `bge-m3` provides embeddings for RAG.
- `llama-guard-3-8b` moderates every input and output.

**Fallback: Groq** (`GROQ_API_KEY` set with wrangler secret, model gpt-oss-20b). It has no
logprobs, so the logprob demos drop back to recorded data.

**Last resort, and the offline path:** precomputed fixtures. Every live demo ships a recording
of real Workers AI output and shows a "live" or "recorded" badge.

**In the browser, no key:**
- transformers.js: tokenizer comparison and a small embedding model for an offline RAG demo.
- WebLLM: an opt-in "download Dot's brain" option for desktop, about 300 MB.
- Chrome's Prompt API: progressive enhancement only.

**Architecture:**
1. wrangler gets a `main` script. Routes under `/api/*` run on the Worker first; everything else
   stays static assets.
2. `/api/llm` accepts only allow-listed `{lessonId, promptId | userText}` requests. The server
   builds the prompts.
3. Abuse controls: Turnstile, the Rate Limiting binding on a hashed IP, a daily per-IP counter,
   and a global daily budget kill switch.
4. Responses are capped at max_tokens 300 or less. Canned prompts are cached with the Cache API.

**Child safety and COPPA** (the amended rule took effect 2026-04-22):
- no accounts
- prompt text is never logged
- IP hashes expire within 24 h
- PII is stripped before sending
- Dot follows a strict system prompt
- Llama Guard checks both directions
- L0–L4 and kid-tagged lessons get chips-only prompts, with no free text

**Content generation:** practice questions can be generated at build time with Workers AI or
Groq and are reviewed by a human. NVIDIA and Gemini are never used for this.

**Package P5-llm**, after wave 0:
- the Worker route
- `lib/llm/client.ts` with the fixture fallback
- an `<AskDot>` lesson component
- a `LiveLLM` kit with logprob bars for the L14 lessons
- a `scripts/ml/record-fixtures.mjs` script

It ships behind a `NEXT_PUBLIC_LLM` flag, which stays off until the bindings and secrets exist.

**Provisioned on 2026-10-21:**
- **Workers AI:** works on the account (id 7f8050dd…). Gemma 4 needs
  `chat_template_kwargs: {enable_thinking: false}`. Without it, the token budget goes to hidden
  reasoning and `content` comes back empty.
- **Turnstile widget** `mathmotion-ask-dot`, managed mode, domain mathmotion.gorantla.dev:
  - public sitekey `0x4AAAAAAFew3SjNHpKhDmu1`
  - its secret is stored as the Worker secret `TURNSTILE_SECRET`
  - for local dev, use Cloudflare's test sitekey
- **Groq:** the user is adding the key as the Worker secret `GROQ_API_KEY`.
- **Free-text Ask Dot:** off for L0–L4 and kid-tagged lessons, which get preset chips only.
  (My call, as recommended.)

**Built in P5-llm (2026-10-21), not yet deployed:**
- `worker/index.ts` + `lib/llm/server.ts`: `/api/llm`, `/api/compare`, `/api/embed`, `/api/session`,
  `/api/status`; `assets.run_worker_first: ["/api/*"]`, so every other path is still pure static assets.
- Chain: Workers AI (gemma / nemotron) → Groq gpt-oss-20b → error, which the client turns into a fixture.
- Llama Guard on free-text input and on every fresh output; PII regex strip; Turnstile → 1 h signed
  HttpOnly cookie; Rate Limiting binding `LLM_RL` (6/min per day-salted IP hash); one SQLite Durable
  Object per UTC day (`LlmBudget`) holding the global neuron total (from `usage.neurons`), Groq calls and
  per-IP counts, wiped by an alarm at midnight UTC; kill switch var `LLM_ENABLED`; Cache API (7 days) for
  canned prompts, served before any challenge. Prompt text is never logged.
- Budget (pricing table + `usage.neurons` measured on the account): a Gemma reply ≈ 2–8 neurons, a Llama Guard check ≈ 9–16 neurons
  (its ~210-token template dominates). Fresh chip answer ≈ 22, free-text answer ≈ 32, kit sample ≈ 10–14,
  3-model compare ≈ 35, bge-m3 ≈ 0. With `LLM_DAILY_NEURONS` = 8000: ≈ 250 free-text or ≈ 360 fresh chip
  answers a day; cached repeats cost 0.
- Kits and docs: `docs/ai-brief.md` "Live LLM kits". Fixtures: `npm run ml:fixtures`.
- Note: on 2026-10-21 `wrangler secret list` for `mathmotion` was empty: `TURNSTILE_SECRET` and
  `GROQ_API_KEY` still have to be put before enabling.

## Non-goals
- Real large models in the browser: no GPT-2 at 626 MB and no Stable Diffusion.
- Webcam or microphone demos.
- Coding notebooks.
- Vendor-specific API tutorials.

## Decisions (2026-10-21)
1. Build all 142 lessons. The bar is "top notch, never before ever after", understandable by all
   ages, with visual treats. See `docs/ai-brief.md`.
2. Placement: new levels L10–L15 on the existing map.
3. GPT-2 in the browser: no. Use the tiny GPT plus precomputed data. (My call, as a non-goal.)
4. Track overview lessons: skipped. The map already shows each track. (My call.)

## Appendix: lesson list (142)
Each line gives: `id`, then the signature visual, then the prerequisites after `·`. Prerequisites
are either existing math lesson ids or lesson ids from this list.

**T1 Foundations (L11):**
- `what-is-learning`: drag points while a rule is fitted live · functions, regression
- `supervised-setup`: drag a hypothesis line and watch the loss counter · what-is-learning
- `loss-functions`: MSE, MAE, Huber, hinge and log-loss react to a residual slider · supervised-setup, loss-surfaces
- `train-test-split`: shuffle-and-split animation with a leakage toggle · supervised-setup
- `bias-variance`: degree slider, resampled fits and the U-curve · train-test-split, regression
- `regularization`: L1 diamond and L2 circle against the loss contours, with a λ slider · bias-variance, least-squares
- `cross-validation`: rotating k-fold strips · train-test-split
- `metrics-classification`: threshold slider moving the ROC and PR curves · train-test-split, conditional-bayes
- `no-free-lunch-pac`: shatter points; VC dimension · bias-variance, permutations-combinations
- `double-descent`: parameter-count slider sweeping past the interpolation threshold · bias-variance

**T2 Supervised (L11):**
- `linear-regression-ml`: gradient-descent path over the (w,b) bowl · least-squares, gradient-descent
- `logistic-regression`: sigmoid surface over a scatter · linear-regression-ml, information-theory
- `softmax-regression`: logit sliders with a temperature control · logistic-regression
- `knn`: regions recolour as k changes · supervised-setup
- `naive-bayes`: spam-filter posterior bars · conditional-bayes
- `decision-trees`: split-by-split partitions with entropy and Gini · information-theory
- `random-forests`: trees vote and variance shrinks · decision-trees, clt
- `gradient-boosting`: residuals fitted stage by stage · decision-trees, gradient-descent
- `svm`: draggable margin and support vectors with a C slider · inner-products, linear-programming
- `kernel-trick`: rings lifted into 3D · svm
- `gaussian-processes`: click observations to grow a posterior band · distributions, kernel-trick
- `glm-mle`: likelihood surface with a prior overlay · conditional-bayes, distributions
- `feature-engineering`: gradient-descent zig-zag on unscaled vs scaled features · linear-regression-ml

**T3 Unsupervised (L11):**
- `k-means`: step through assign and update · inner-products
- `gmm-em`: ellipses through EM steps · k-means, distributions
- `hierarchical-clustering`: dendrogram cut and DBSCAN ε · k-means
- `pca-ml`: rotate the projection axis to see reconstruction error · pca, svd
- `tsne-umap`: perplexity slider · pca-ml, information-theory
- `autoencoder-linear`: bottleneck width slider · pca-ml
- `density-estimation`: KDE bandwidth slider · distributions
- `anomaly-detection`: draggable outlier and isolation forest · density-estimation
- `bayes-nets`: clamp evidence and watch beliefs propagate · conditional-bayes, graphs
- `hmm`: Viterbi path through the trellis · markov-chains, bayes-nets
- `mcmc`: Metropolis walker on a posterior · markov-chains, random-walks
- `variational-inference`: fit q to a bimodal p, comparing forward and reverse KL · information-theory

**T4 Neural core (L12):**
- `perceptron`: line rotates on each mistake; XOR fails · logistic-regression
- `mlp`: Playground-style network with a live decision boundary · perceptron, matrix-transformations
- `activations`: activation functions and their derivatives · mlp
- `universal-approx`: ReLU bumps fitting a drawn curve · mlp
- `space-folding`: grid warped layer by layer · matrix-transformations, mlp
- `computational-graphs`: micrograd-style graph · backpropagation, jacobian
- `vanishing-gradients`: gradient heat strip per layer · computational-graphs
- `initialization`: activation histograms for Xavier, He and naive init · vanishing-gradients, distributions
- `normalization`: BatchNorm and LayerNorm re-centering · initialization
- `dropout`: flickering neurons · regularization, mlp
- `residual-connections`: loss smoothness with and without skips · vanishing-gradients, loss-surfaces

**T5 Training (L12):**
- `sgd-minibatch`: noisy path vs full-batch path · gradient-descent
- `momentum`: ball rolling in a ravine · sgd-minibatch
- `adaptive-optimizers`: Adam vs RMSProp race on Rosenbrock · momentum
- `lr-schedules`: warmup and cosine schedules · adaptive-optimizers
- `loss-landscape-geometry`: sharp vs flat minima · loss-surfaces
- `data-augmentation`: augmentation grid · train-test-split
- `hyperparameter-search`: grid vs random vs Bayesian optimization · gaussian-processes
- `mixed-precision`: fp16/bf16 bit layout and quantization · number-systems
- `distributed-training`: animated all-reduce · sgd-minibatch

**T6 Vision (L13):**
- `images-as-tensors`: zoom into pixels and channels · matrix-transformations
- `cnn-layers`: editable kernel, stride and padding · convolution
- `pooling-receptive-field`: click an output to see its receptive field · cnn-layers
- `cnn-architectures`: timeline from LeNet to ResNet · cnn-layers, residual-connections
- `cnn-explainer`: walk through TinyVGG · cnn-architectures
- `feature-visualization`: what each layer sees · cnn-explainer
- `object-detection`: IoU and NMS · cnn-architectures
- `segmentation`: U-Net masks · object-detection
- `vision-transformer`: image split into patches, then tokens · transformer-block
- `clip-contrastive`: image–text similarity matrix · embeddings, vision-transformer

**T7 Sequences and transformers (L13):**
- `text-as-data`: bag of words and TF-IDF · inner-products
- `tokenization`: live BPE merges · text-as-data
- `embeddings`: king − man + woman · dot-cross-product, pca-ml
- `language-models-ngram`: next-word bars with a temperature control · markov-chains, information-theory
- `rnn`: unrolled hidden-state strip · mlp, vanishing-gradients
- `lstm-gru`: gate valves · rnn
- `seq2seq`: the bottleneck vector · lstm-gru
- `attention`: query sweeping over keys · seq2seq, softmax-regression
- `self-attention-qkv`: Q/K/V ribbons and a heatmap · attention, matrix-transformations
- `multi-head-attention`: heads attending to different patterns · self-attention-qkv
- `positional-encoding`: sinusoids and RoPE rotation · fourier-transform, complex-rotation
- `transformer-block`: the residual stream · multi-head-attention, normalization, residual-connections
- `bert-vs-gpt`: toggle between causal and bidirectional masks · transformer-block
- `attention-efficiency`: tiles for flash, linear and sparse attention · self-attention-qkv, algorithms-complexity

**T8 LLMs (L14):**
- `llm-walkthrough`: 3D nano-GPT dataflow · transformer-block
- `pretraining-objective`: perplexity stream · language-models-ngram, information-theory
- `sampling-decoding`: temperature, top-k, top-p and beam search · pretraining-objective
- `scaling-laws`: Chinchilla frontier · pretraining-objective
- `kv-cache-inference`: prefill vs decode · transformer-block
- `moe`: router and load balancing · transformer-block
- `fine-tuning-lora`: ΔW = BA with a rank slider · svd
- `instruction-tuning`: base vs SFT outputs · fine-tuning-lora
- `rlhf`: preferences → reward → policy shift · instruction-tuning, policy-gradients
- `dpo`: chosen vs rejected logit gap · rlhf
- `prompting-icl`: few-shot examples shifting the output · sampling-decoding
- `chain-of-thought-reasoning`: test-time compute curve · prompting-icl
- `rag`: query → nearest chunks → answer · embeddings, prompting-icl
- `vector-search`: hops through an HNSW graph · embeddings, graphs
- `agents-tools`: the think → act → observe loop · prompting-icl
- `multimodal-llm`: image patches entering the token stream · vision-transformer, llm-walkthrough

**T9 Generative (L15):**
- `generative-overview`: taxonomy map · density-estimation
- `autoregressive-models`: pixel-by-pixel generation · generative-overview
- `vae`: draggable latent grid with a KL/reconstruction trade-off slider · variational-inference, autoencoder-linear
- `gan`: GAN-Lab-style 2D view · game-theory, mlp
- `gan-failure`: mode collapse and WGAN · gan
- `normalizing-flows`: warp with the Jacobian determinant · jacobian, determinant
- `energy-models`: Langevin particles · mcmc, gradient
- `diffusion`: swiss roll noised and then denoised · energy-models, markov-chains
- `guidance-latent-diffusion`: guidance scale slider · diffusion, vae
- `flow-matching`: straight vs curved paths · diffusion, slope-fields
- `gen-evaluation`: FID as Gaussian overlap · gan, distributions

**T10 RL (L15):**
- `rl-intro`: gridworld robot · probability-basics
- `bandits`: regret of ε-greedy, UCB and Thompson sampling · rl-intro, distributions
- `mdp`: editable gridworld · markov-chains, bandits
- `bellman-dp`: value ripple · mdp
- `monte-carlo-rl`: rollouts · bellman-dp
- `td-learning`: TD error flashes · monte-carlo-rl
- `q-learning`: cliff walk, SARSA vs Q-learning · td-learning
- `function-approx-dqn`: replay buffer · q-learning, mlp
- `policy-gradients`: REINFORCE nudges · gradient-descent, mdp
- `actor-critic-ppo`: PPO clipped objective · policy-gradients
- `model-based-mcts`: MCTS tree on tic-tac-toe · game-search, q-learning
- `exploration`: curiosity coverage · bandits
- `multi-agent-rl`: self-play in a matrix game · game-theory, policy-gradients

**T11 Classical AI (L10):**
- `intelligent-agents`: vacuum world · logic
- `uninformed-search`: maze race between BFS, DFS and UCS · graphs, shortest-paths
- `informed-search`: A* with drawable walls · uninformed-search
- `local-search`: simulated annealing and a genetic algorithm · informed-search
- `game-search`: minimax and alpha-beta · game-theory, uninformed-search
- `csp`: Sudoku with AC-3 · trees-coloring
- `propositional-inference`: DPLL and the 3-SAT phase transition · boolean-algebra, logic
- `first-order-logic`: step through unification · propositional-inference
- `planning`: STRIPS blocks world · first-order-logic, informed-search
- `knowledge-representation`: knowledge-graph triples · graphs
- `bayes-net-inference`: variable elimination vs sampling · bayes-nets
- `decision-theory`: expected-utility tree · conditional-bayes

**T12 Graphs, interpretability, safety (L15):**
- `gnn`: message-passing pulses · graphs, mlp
- `recommender-systems`: low-rank fill of a ratings matrix · svd
- `self-supervised`: MAE masked patches · clip-contrastive
- `interpretability-saliency`: integrated gradients and SHAP · computational-graphs, game-theory
- `mech-interp-circuits`: induction head · multi-head-attention
- `superposition-sae`: toy model of superposition · autoencoder-linear
- `adversarial-examples`: ε slider (panda → gibbon) · gradient, cnn-explainer
- `fairness`: per-group thresholds · metrics-classification
- `calibration-uncertainty`: reliability diagram · metrics-classification
- `alignment-safety`: reward-hacking gridworld · rlhf, rl-intro
- `evals-benchmarks`: contamination toggle · train-test-split

Before P5-0, check every prerequisite id against `content/curriculum.json`. Some names in the
research, such as `number-systems`, `complex-rotation`, `functions` and `matrices`, may not match
real ids exactly; map them to the nearest existing lesson.
