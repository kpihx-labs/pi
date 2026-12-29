# self-model/RESEARCH.md — technical map of self-modeling & world models

> Deep research map for Law 4 (`../IDEAS.md`). Every external citation is a primary source; every
> π claim links to a concrete runnable proof. Position: **a system that predicts, audits and
> corrects its own behavior has a functional self-model** — no stronger consciousness claim.

---

## 1. LeCun's AMI / JEPA world models (2022–2026)

**Core idea.** Learn to predict in an abstract joint-embedding space rather than reconstructing
pixels or generating tokens. Unpredictable detail is discarded; planning becomes comparison of
predicted latent states under a cost, with action closing the loop.

| Source | Contribution | Verified numbers / mechanism |
|---|---|---|
| LeCun, *A Path Towards Autonomous Machine Intelligence* (2022); Dawid & LeCun, [arXiv:2306.02572](https://arxiv.org/abs/2306.02572) (Les Houches 2022 lectures, J. Stat. Mech. 2024) | The AMI architecture: **Configurator + World Model + Cost / Intrinsic Motivation + Short-Term Memory + Actor**; energy-based latent-variable H-JEPA | energy-based scoring; hierarchical joint-embedding predictive architecture |
| **I-JEPA**, Assran et al., [arXiv:2301.08243](https://arxiv.org/abs/2301.08243) (ICCV 2023) | From a context block, predict representations of masked target blocks in the same image | large semantic targets + spatially distributed context produce semantic features without hand-crafted augmentations; ViT-H/14 on 16 A100 <72 h |
| **V-JEPA**, Bardes et al., [arXiv:2404.08471](https://arxiv.org/abs/2404.08471) (2024) | Pure feature prediction from video — no pretrained image encoder, text, negatives or reconstruction | ViT-H/16 frozen backbone: `81.9%` Kinetics-400, `72.2%` SSv2, `77.9%` ImageNet-1K |
| **V-JEPA 2**, Assran et al., [arXiv:2506.09985](https://arxiv.org/abs/2506.09985) (2025) | Action-free pretraining on >1M h video, then latent action-conditioned post-training (V-JEPA 2-AC) | `77.3` top-1 SSv2, `39.7` R@5 Epic-Kitchens-100; `84.0` PerceptionTest / `76.9` TempCompass at 8B; zero-shot Franka pick-and-place after `<62 h` unlabelled Droid video, no task reward |
| **VL-JEPA**, Chen et al., [arXiv:2512.10942](https://arxiv.org/abs/2512.10942) (2025, rev. 2026) | Predict continuous target *text embeddings* instead of autoregressive tokens; lightweight decoder invoked only when needed | `50%` fewer trainable params, `2.85×` fewer decoding ops with selective decoding; 1.6B comparable to classical VLMs on VQA |
| **V-JEPA 2.1**, Mur-Labadia et al., [arXiv:2603.14482](https://arxiv.org/abs/2603.14482) (2026) | Dense predictive loss + deep hierarchical self-supervision + multi-modal tokenizers | `7.71` mAP Ego4D, `40.8` R@5 EPIC-KITCHENS, `+20` points real-robot grasping over V-JEPA-2 AC |
| **RoboJEPA** [arXiv:2610.10515](https://arxiv.org/abs/2610.10515), **V-JEPA Policy** [arXiv:2609.37250](https://arxiv.org/abs/2609.37250) (2026) | Scaling law of latent imagination error; predictive latents as a world-action model foundation | 8B predictor across 12 embodiments; 0.9B V-JEPA Policy competitive on LIBERO / RoboCasa-GR1 |

**Mapping onto π's AMI instantiation:**

| AMI component | π implementation | Status |
|---|---|---|
| Configurator | arbiter (`../agentic/IDEAS.md`): silence by default, independent veto | designed; measured failures on record |
| World Model | living field + living graph (`../memory/`), extended to world + human + self | 24 measured POCs |
| Cost / Intrinsic Motivation | surprise + importance + urgency (`../memory/FIELD_SYNTHESIS.md`) | measured (`poc_004`, `poc_011`, `poc_012`) |
| Short-Term Memory | superficial field layer + session Schematic IR | measured (`poc_021`, `poc_022`) |
| Actor | vocal / visual / agentic poles through typed ports | prototype (`../vision/o-prototype/`) |

**The decisive divergence:** every published JEPA system above separates large-scale pretraining
from deployment and freezes its representations. Law 1 forbids that sequence. π requires
prediction, acting, surprise and update superposed on one live stream, with a fast state clock
inside the reaction window and a slow model clock that never blocks it. VL-JEPA's *selective
decoding* is a useful adjacent principle: surface language / narration only when needed, keep the
rest in latent state.

---

## 2. Attention Schema Theory — Graziano

**Claim.** The brain constructs a simplified internal model (**attention schema**) of its own
attentional processes; that schematic model is what the system uses to monitor, report and control
attention, and is the basis of subjective experience (Graziano, *The Attention Schema Theory of
Consciousness*, Frontiers in Psychology 2019; Graziano & Webb 2015).

**Computational test.** Farrell, Ziman & Graziano, *Testing Components of the Attention Schema
Theory in Artificial Neural Networks*, [arXiv:2411.00983](https://arxiv.org/abs/2411.00983)
(2024, rev. 2025): adding an attention schema to transformer agents (1) improves categorizing
*other* agents' attention states, (2) produces attention patterns easier for others to categorize,
(3) improves joint cooperative painting where agents must predict each other — and the gain is
specific to attention-prediction tasks, not a general complexity effect.

**π reading.** The **Witness** is a concrete attention/quality schema over π's own produced state;
the orb in O is its readable surface (tilts when unsure, pulses when listening, breathes in
silence). Attention Schema Theory supplies the *functional* justification for making the schema
explicit and inspectable, rather than hiding self-monitoring inside logits. Prediction of the
*human's* attention (focus, cuts, silence) is the symmetric half of the same mechanism.

---

## 3. Active Inference / Free Energy — Friston

**Claim.** Perception, action and learning are one variational minimization: the generative model
minimizes **variational free energy**
$F(s,\mu) = \mathbb{E}_{q(\vartheta|\mu)}[\ln q(\vartheta|\mu) - \ln p(s,\vartheta)]$, with
fast changes of internal state $\mu$ (inference) and slow changes of model topology (learning) as
two timescales of one objective (Friston, *The free-energy principle: a unified brain theory?*,
Nature Reviews Neuroscience 11:127–138, 2010; *Active Inference and Free Energy*, 2022).

**Expected free energy** decomposes into epistemic and pragmatic value:

$$G_\tau = \underbrace{\mathbb{E}_{q(o_\tau)}\!\left[D_{KL}\big(q(s_\tau|o_\tau)\,\|\,p(s_\tau|o_\tau)\big)\right]}_{\text{epistemic value: exploration}} \;-\; \underbrace{\mathbb{E}_{q(o_\tau)}[\ln p(o_\tau)]}_{\text{pragmatic value: exploitation}}$$

**π reading.** This is the formal version of `../IDEAS.md` §0: *"exploration and exploitation are
the same act"*, with no $\varepsilon$-greedy phase switch. It also matches π's two clocks
(ms-scale kinematic/state update, long-scale topology sedimentation) and the surprise-as-learning
signal. Live R&D notebooks derived this decomposition explicitly for a Langevin particle field
(`../foundations/o-protocol.md` §7): touch = localized potential well, voice = dynamic diffusion
temperature. **Open question in π:** is the living field a Helmholtz machine / free-energy
minimizer rather than only a Laplacian predictor? (`../memory/FIELD_SYNTHESIS.md` §7).

---

## 4. Self-Modeling — Schmidhuber & Lipson

- **Schmidhuber**: a system that learns to compress and predict its own behavior and its own
  learning process acquires a self-model without any homunculus; self-referential prediction and
  curiosity drive competence (self-modeling / meta-learning line, 1990s–2000s).
- **Kwiatkowski, Hu, Chen & Lipson**, *On the Origins of Self-Modeling*,
  [arXiv:2209.02010](https://arxiv.org/abs/2209.02010) (2022): a self-model predicts the
  agent's own dynamics so it can evaluate candidate behaviors *internally* instead of by costly
  physical experimentation; measured **`R² = 0.90`** correlation between robot degrees of freedom
  and the added value of self-modeling over direct learning.
- **Hu, Lin & Lipson**, *Teaching Robots to Build Simulations of Themselves*,
  [arXiv:2311.12151](https://arxiv.org/abs/2311.12151) (Nature Machine Intelligence, 2025):
  self-supervised video observation lets a robot predict its own morphology/kinematics, plan
  internally, and detect abnormalities and damage.
- **Jhunjhunwala, Goldfeder & Lipson**, *Evidence of an Emergent "Self" in Continual Robot
  Learning*, [arXiv:2603.24350](https://arxiv.org/abs/2603.24350) (2026): under *continual*
  learning (variable tasks), robots develop an **invariant subnetwork** significantly more stable
  than a constant-task control (`p < 0.001`), functionally important for adaptation — proposed as
  a principled marker of "self" as the persistent invariant part of cognition.

**π reading.** The last result is unusually close to Law 4 + Law 1: a self-model is not a static
portrait but the **invariant part of a continually learning system**, which is exactly what makes
self-prediction possible on a live stream. Self-referential surprise on one's own decisions is
the training signal that keeps that invariant calibrated.

---

## 5. Test-Time Training — Yu Sun

| Source | Mechanism | Relevance to π |
|---|---|---|
| Sun et al., *Test-Time Training with Self-Supervision for Generalization under Distribution Shifts*, [arXiv:1909.13231](https://arxiv.org/abs/1909.13231) (ICML 2020) | Turn a single unlabeled test sample into a self-supervised update *before* predicting; extends to an online stream | direct formal cousin of Law 1 + Law 2: no frozen deployment phase |
| Wang et al., *Test-Time Training on Video Streams*, [arXiv:2307.05014](https://arxiv.org/abs/2307.05014) (2023) | **Online TTT**: current model initialized from previous model, trained on current frame + small window; outperforms fixed model by >2.2× / 1.5× on instance / panoptic segmentation and beats offline TTT — *locality* is an advantage | the two-clock, local-update discipline of `../IDEAS.md` §0 |
| Tandon et al., *End-to-End Test-Time Training for Long Context*, [arXiv:2512.23675](https://arxiv.org/abs/2512.23675) (2025–26) | Standard sliding-window Transformer continues learning at test time via next-token prediction, compressing context into weights; constant inference latency, `2.7×` faster than full attention at 128K | memory = maintained weights/state, not a growing context window (`../memory/IDEAS.md`) |
| Dalal et al., *One-Minute Video Generation with Test-Time Training*, [arXiv:2504.05298](https://arxiv.org/abs/2504.05298) (CVPR 2025) | TTT layers with expressive neural hidden states; `+34` Elo over Mamba-2 / Gated DeltaNet / sliding window | expressive hidden state as the substrate of a live world model |

**π reading.** TTT proves the *mechanism* of zero train/inference split is viable; π adds the
normative constraint of Law 3 (honest doubt) and Law 4 (the test-time update targets *oneself*
as well as the world).

---

## 6. Adjacent self-verification & hierarchy

- **DSVD / Streaming-VR (EMNLP 2025)**: dynamic self-verify decoding with parallel probing heads
  + local rollback; streaming verification ~`1.95×` faster than full-sequence verification;
  `37.6%` of errors propagate from early tokens. π's per-token Witness instantiates the same
  principle on symbolic drawings **without trained probing heads** (`poc_019_per_token.py`).
- **HRM (arXiv:2506.21734)**: H/L two-timescale hierarchical convergence, O(1) local gradients,
  adaptive halting, 27M params / ~1000 samples, no pretraining/CoT. π measured the drawing
  instantiation (`poc_013_hierarchical.py`: `2.59×` better than random) and OSTRAL mapped H/L
  onto inter-session geometric episode memory (`../foundations/ostral-hrm.md`).

---

## 7. Concrete links to our own POCs (Law 4 evidence)

| POC | What is predicted | Self-referential surprise / audit | Measured result |
|---|---|---|---|
| [`../memory/field-pocs/poc_004_surprise.py`](../memory/field-pocs/poc_004_surprise.py) | the field's own next state | mean absolute prediction error on incoming stimulus | regular `0.0171→0.0014` (`−91.9%`); novelty `~47×` (`0.0659`); re-adaptation `−97.9%`; noise stays `~0.0472` |
| [`../memory/field-pocs/poc_018_witness.py`](../memory/field-pocs/poc_018_witness.py) | quality of the system's own drawing | spatial audit (overlap, orphan) + second look before delivery | `0.75` (2 issues) → repair → `1.00` clean → honest narration |
| [`../memory/field-pocs/poc_019_per_token.py`](../memory/field-pocs/poc_019_per_token.py) | each token's own placement | audit *at placement*, immediate source repair | defect caught `(1,0)` at token 3; `1` total defect vs `3` post-hoc |
| [`../memory/field-pocs/poc_020_semantic_witness.py`](../memory/field-pocs/poc_020_semantic_witness.py) | whether the drawn meaning matches memory | relation-level semantic audit (no external verifier) | spatial `1.0` blind to `inode→permissions`; semantic flags and removes only that relation |
| [`../memory/field-pocs/poc_014_interactive.py`](../memory/field-pocs/poc_014_interactive.py) | the human's cut to the target | error spike against the changed target + re-plan | surprise `5.6×`; re-focus `1.8×` better than no-replan |
| [`../memory/field-pocs/poc_017_symbolic_refocus.py`](../memory/field-pocs/poc_017_symbolic_refocus.py) | the edited graph | structural error `0→3`, exact cut/add re-plan | 4 tokens, error `0` vs no-replan `3` |

Full 30-phase synthesis: [`../memory/FIELD_SYNTHESIS.md`](../memory/FIELD_SYNTHESIS.md);
architecture spine: [`../RESEARCH.md`](../RESEARCH.md); Law 4 statement: [`IDEAS.md`](IDEAS.md).

---

## 8. Measurement program for the self-model pole

Concrete, falsifiable experiments to run next — in the measured style of the field program
(one variable per contrast, calibrated thresholds, no claim without a number):

1. **Confidence calibration test.** On a recorded stream, emit `(self-prediction of answer +
   confidence)` before the acting pole responds; log whether a human correction follows. Measure
   calibration curve and Brier/ECE before and after self-surprise updates — with **no hand-set
   gain** (Law 2).
2. **Arbiter self-prediction.** Predict "speak / silence / ask" before the arbiter decides, on
   the recorded failures (`address 0.24`; `Stop stop assistant stop talking`). Does
   self-referential surprise flag the wrong decision *before* delivery, and does the independent
   veto remain fast (no LLM on the fast path)?
3. **Two-clock self-update latency.** Fast state correction inside the reaction window vs slow
   predictor refinement; measure both latency distribution and drift of calibration over hours.
4. **Per-token semantic self-audit.** Extend `poc_019_per_token.py` from spatial overlaps to
   semantic relation checks at placement time (combining `poc_019` + `poc_020`): does in-the-act
   semantic auditing prevent error propagation as spatial auditing does (1 vs 3 defects)?
5. **Self-model vs reject memory.** On OSTRAL's geometric curriculum, test whether
   self-referential surprise predicts and reduces repeat-illegal rate better than keep/reject
   mean embeddings (`../foundations/ostral-hrm.md` C5, `0.225→0.000`).
6. **Invariant-subnetwork probe.** Under π's continual stream, does a stable internal core
   emerge that supports self-prediction across tasks (Lipson 2026 hypothesis), while task-specific
   memories keep updating?

**Standing constraint:** nothing in this pole may introduce a hand-tuned self-confidence constant
or a phase gate. If a self-model needs a separate training run, it is not a π self-model.
