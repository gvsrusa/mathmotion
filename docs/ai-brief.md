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
