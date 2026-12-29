# π — unified research spine

> The single spine of the project: four laws, world models, self-modeling, living-field
> memory, and tactile/voice-first co-creation. Every quantitative claim below is backed by a
> runnable proof in `memory/field-pocs/` or a measured prototype in `vision/o-prototype/`.
> Start with `IDEAS.md` for the laws; this file is the map of *why they converge*.

---

## 0. The convergence in one paragraph

π began as a refusal of the chatbox: a transcript is a trace, not a state; the turn is not the
work; the interface is a lens, not the agent (`IDEAS.md` §1–2). From that refusal came four laws
— **100% stream / 100% live**, **nothing is tuned, everything is learned**, **every model knows
when it does not know**, and **self-modeling (predicting oneself)**. Independently, the research
program synthesized under `foundations/` and `memory/FIELD_SYNTHESIS.md` arrived at the same
destination from three directions: (1) a continuous memory field where the Laplacian is the
generator of attention and surprise is the learning signal; (2) an O protocol where the human and
agent co-draw on a zero-chrome sheet with two inks, a voice and a circle-as-seal, and the agent
audits its own output before delivery; (3) a geometric, mute-first OSTRAL twin whose automatic
consciousness understands, keeps and rejects geometric episodes. Yann LeCun's AMI / JEPA program
(2022–2026) supplies the third convergence: **predict in abstract latent space, act through a
world model, and dissolve the train/inference boundary.** π's distinctive requirement is that the
world model must include *the world, the human, and π itself*, continuously, with no phase gate.

---

## 1. The four laws as a research program

| Law | Statement | Engineering consequence | Evidence in π |
|---|---|---|---|
| **1** | 100% stream, 100% live | no phase gate; useful from second zero; fast state clock never waits for slow model clock | `voice/ear/` POC; `memory/field-pocs/` all 24 scripts run online |
| **2** | nothing is tuned, everything is learned | no hand-set threshold in a decision path; one labelled correction obeyed now, absorbed into weights later | threshold-calibration discipline in `memory/FIELD_SYNTHESIS.md`; `voice/ear/TODO.md` |
| **3** | every model knows when it does not know | doubt is an output; "unknown" is a first-class answer; kinds of not-knowing map to learn / ask / abstain | `poc_004_surprise.py`, `poc_020_semantic_witness.py` |
| **4** | self-modeling (predicting oneself) | the system predicts its own next state, decision and hesitation, and learns from self-referential surprise | `poc_004_surprise.py`, `poc_018_witness.py`, `poc_019_per_token.py`, `self-model/IDEAS.md` |

The two-clock split is the load-bearing detail of Law 1. Fast (ms–s): which cluster, which name,
which sound, the running statistics that set the boundary — inside the reaction window, no round
trip. Slow (hours–days): an embedding refined, a classifier adapted, a threshold re-estimated —
never blocking inference. Calibration is dissolved into the stream, not abolished.

---

## 2. Yann LeCun's AMI / JEPA world models (2022–2026)

**Thesis.** An autonomous intelligent system learns a world model by self-supervised prediction in
an *abstract representation space*, discarding unpredictable pixel / token detail. Planning is
comparison of predicted latent states under a cost; action closes the loop through the world.

**Lineage (verified primary sources):**

| Year | Work | What it establishes |
|---|---|---|
| 2022 | LeCun, *A Path Towards Autonomous Machine Intelligence*; Dawid & LeCun, [arXiv:2306.02572](https://arxiv.org/abs/2306.02572) (Les Houches lectures) | The AMI architecture: Configurator, World Model, Cost / Intrinsic Motivation, Short-Term Memory, Actor; hierarchical JEPA (H-JEPA); energy-based latent-variable formulation |
| 2023 | I-JEPA, [arXiv:2301.08243](https://arxiv.org/abs/2301.08243) (CVPR) | Predict target-block *representations* from a context block; large semantic targets + distributed context are the design that yields semantic features without hand-crafted augmentations |
| 2024 | V-JEPA, [arXiv:2404.08471](https://arxiv.org/abs/2404.08471) | Video feature prediction alone (no reconstruction, text or negative examples): ViT-H/16 frozen backbone reaches 81.9% Kinetics-400, 72.2% Something-Something-v2, 77.9% ImageNet-1K |
| 2025 | V-JEPA 2, [arXiv:2506.09985](https://arxiv.org/abs/2506.09985) | 1M+ hours of video; 77.3 top-1 SSv2, 39.7 R@5 Epic-Kitchens-100; V-JEPA 2-AC post-trained on <62 h unlabelled robot video, zero-shot planning on Franka arms |
| 2025–26 | VL-JEPA, [arXiv:2512.10942](https://arxiv.org/abs/2512.10942) | Predict continuous target *text embeddings* instead of autoregressive tokens: 50% fewer trainable parameters, 2.85× fewer decoding ops with selective decoding; decoder invoked only when needed |
| 2026 | V-JEPA 2.1, [arXiv:2603.14482](https://arxiv.org/abs/2603.14482) | Dense predictive loss + deep hierarchical self-supervision: 7.71 mAP Ego4D, 40.8 R@5 EPIC-KITCHENS, +20 points real-robot grasping over V-JEPA-2 AC |
| 2026 | RoboJEPA [arXiv:2610.10515](https://arxiv.org/abs/2610.10515), V-JEPA Policy [arXiv:2609.37250](https://arxiv.org/abs/2609.37250) | Scaling laws for latent imagination error; predictive latents as a foundation for world-action models |

**Where π converges, and where π departs.**

- *Converges*: prediction in latent space rather than pixels/tokens; a cost/intrinsic-motivation
  signal; short-term situational memory; an actor; separation of slow semantic prediction from fast
  motor execution (`vision/IDEAS.md`).
- *Departs*: published JEPA systems still separate a pretraining phase from deployment and freeze
  the encoder. Law 1 forbids that split. π's latent state is updated on every observation, and
  the world model covers **world + human + self** on one clock (`IDEAS.md` §World Models).
- *Bridge already measured in π*: latent prediction with surprise (`poc_004_surprise.py`),
  information-gain-driven action (`poc_013_hierarchical.py`, `poc_014_interactive.py`),
  importance/urgency as intrinsic motivation (`poc_011_importance.py`, `poc_012_urgency.py`),
  hierarchical convergence with adaptive halting (HRM, `foundations/ostral-hrm.md`).

---

## 3. Self-modeling / metacognitive prediction

The self-model pole (`self-model/IDEAS.md`, `self-model/RESEARCH.md`) is Law 4 made architectural:
the system predicts what it is about to answer, hesitate on, or decide, and learns from the error
between that prediction and its actual behavior.

| Line of work | Core claim | π reading |
|---|---|---|
| **Graziano — Attention Schema Theory** | consciousness arises from an internal *schematic model of attention*: the brain represents what it is attending to, and that representation is what it reports as subjective experience | the Witness is an explicit self-schema over the system's own drawn state; the orb in O is its readable surface |
| **Friston — Active Inference / Free Energy** | perception, action and learning minimize variational free energy; expected free energy splits into epistemic value (exploration) and pragmatic value (exploitation) — no separate explore/exploit switch | derived and measured in `foundations/o-protocol.md` (Live notebooks) and `poc_004_surprise.py`; matches Law 1's "exploration and exploitation are the same act" |
| **Schmidhuber / Lipson — Self-Modeling** | a system that compresses and predicts its own behavior, including its own learning process, acquires a functional self-model without a separate homunculus | self-referential surprise on internal decisions, not merely external targets |
| **Yu Sun — Test-Time Training** | the model continues to adapt from its own stream at inference time (ICML 2020; Masked Autoencoders NeurIPS 2022; expressive hidden states NeurIPS 2024) | Law 1 + Law 2: "useful from second zero", corrections obeyed now and absorbed into the weights |
| **HRM (arXiv:2506.21734)** | two-timescale recurrent reasoner (H slow plan, L fast compute) with hierarchical convergence and O(1) local gradients | measured in `poc_013_hierarchical.py` (2.59× better than random) and OSTRAL inter-session retrieval (`foundations/ostral-hrm.md`) |
| **DSVD / Streaming-VR (EMNLP 2025)** | on-the-fly self-verification during generation prevents error propagation; local rollback beats full regeneration | `poc_019_per_token.py`: 1 total defect vs 3 post-hoc; immediate repair at the source |

**The operational claim:** awareness is not *when you look*, it is *when you act*. Per-token
auditing turns self-modeling into a control loop, not a post-mortem report.

---

## 4. Living-Field Memory (Laplacian + Hebbian + sleep)

Full evidence synthesis: `memory/FIELD_SYNTHESIS.md` (all 30 phases, LITERATURE, LOG). Method
thesis: **transformer attention is graph diffusion — the Laplacian is its generator**
(arXiv 2507.21040, Curry 2025, Candanedo 2604.09560, arXiv 2607.10677, DIFFormer JMLR 26);
CONSCIOUS runs the same operator in the regime transformers cannot reach — continuous, online,
one sample at a time, **memory = the field**.

The architecture has two plateaus and three timescales:

- **Continuous field** (`u_{t+1} = u_t + hαΔu − hβu + S`): CFL bound `h ≤ 2/(8α+β)`, analytic mode
  factor `0.9956` = empirical `0.9956`; low frequencies persist, high frequencies fade.
- **Hebbian plasticity** (`w += η a_i a_j − λw`): unique fixed point `w* = (η/λ)c`, contraction
  rate `(1−λ)^t`; signal-to-noise `3.2` measured vs `3.0` predicted from `p/q = 0.6/0.2`.
- **Three-layer living graph**: superficial (the recent, detailed, fragile) → intermediate → deep
  (compressed concepts). Evocation = cosine kernel on semantic fingerprints, `0.90` precision@3,
  50→10 concepts preserving recall. The field/superficial-graph split was *discovered by a
  measured saturation failure* when six blobs were blended into one field.
- **Consolidating rest** (awake/rest cycle): replay + diffusion to a deep layer with 10× slower
  decay and 10× less interference. Plain Hebb retains `0.05` under sequential interference; rest
  retains `0.91` (**19×**) with acquisition `1.0000`. Capacity: plain dies at `N=2` (retention ∝
  1/N, `0.025` at N=30); rest stays **flat `0.83±0.01` for N=2..30**. The bottleneck becomes
  replay cost, not memory.
- **Importance & urgency** allocate that cost: selective replay matches full replay on important
  memory (`0.830 = 0.830`) at `0.54×` cost; urgency protects a low-importance deadline task
  `63.7×` and decays monotonically with its protection window.
- **Cortices & cross-modal propagation**: learned bundles (V→A `0.15→0.59`), visual-only stimulus
  evokes motor output `8.42` = `4.06×` unlearned baseline ("baby says papa").
- **Surprise**: Laplacian self-prediction `−91.9%` on regularity, `~47×` spike on novelty,
  `−97.9%` readaptation, noise never learned.
- **Output is the field**: session energy `0→85.6` (`+21.4`/entity), alive in silence (`85.6→84.0`),
  `34.3×` surprise on novelty, `1943` heat pixels rendered on the sheet. **Two inks, one memory**:
  human blue stroke `+17.1`, agent red `+17.1`, blue survives the heartbeat, blue region `13.10`
  = red region `13.10`.
- **Semantic fingerprints**: n-gram lexical kernels fail on paraphrases (`0.40` precision@1);
  LLM canonicalization of *both sides* gives `+0.10..+0.30` (stochastic range, 4 runs) and in the
  engine mean analogy precision `0.38→0.75` (`+0.38`), eliminating the spurious "filtre"
  analogy. The field is only as semantic as the fingerprint that seeds it (`corr −0.06` lexical vs
  `−0.31` semantic).

Honest limits carried forward: paraphrase gap, 2D projection loss (SOM layout candidate), query
echo in deterministic draw, real microphone needs a non-headless browser, O(N²) replay cost.

---

## 5. Tactile / voice-first co-creation (the O protocol)

Sources distilled in `foundations/o-protocol.md`; runnable prototype in `vision/o-prototype/`.

**The medium, not the answer, was the problem.** Typing a question into a chat bubble is the 1970s
terminal disguised as a conversation. Humans think spatially: a sheet, boxes, arrows, circles,
revisions. O is a protocol for co-creation on a **shared plane**:

- **Infinite zero-chrome sheet**, a quietly breathing living background (the field itself) and a
  small luminous presence (**orb**) that listens, speaks, thinks, hesitates, breathes.
- **Two inks**: blue = human, red = agent. Never mixed, always interacting. Ownership is visual
  and therefore trust is visible.
- **Voice-first**, continuous, no wake word; text is only ephemeral subtitles or an exceptional
  temporary input. Questions, instructions, proposals, validations, vocal gestures, silence.
- **Circle-as-seal**: the universal pre-linguistic gesture of validation separates two phases.
  *Live*: read-only tools, everything exploratory, nothing irreversible. *Sealed*: write/execute
  tools enabled **only inside the circle bounds**; undoable by gesture or word at any moment.
- **The agent watches itself draw** (Witness): overlaps, orphan arrows, orientation, label
  overflow → repair → second look → honest narrated report. No schema is delivered unlooked-at.
- **Schematic IR v1** is the only shared state: four layers — session, semantic, discursive,
  motor. Everything human or agent does mutates the IR; the IR alone determines the sheet.

**Measured loop (30 phases, 24 POCs, 72 engine tests + 27 doctests, browser E2E):**
EVOKE → DRAW (per-token audited) → CUT → RE-FOCUS → LOOK → REPAIR → NARRATE, closed through
voice (`speak → ingest → evoke → draw → adjust → audit → narrate → speak`) and through a real book
(`book.ingest`: 166 words → 13 fragments, 13 graph nodes + field `0→51.5`, 10 self-wired edges).
Differentiator against GeoSketch, SketchAgent, DSVD, Streaming-VR: **the same loop, zero mass
training.**

**Live notebooks** (`foundations/o-protocol.md` §From Live to O): the earlier physics-first
exploration proposed a continuous latent topological field $\mathcal{H}_t$ driven by gesture +
prosody, Fokker–Planck / Wasserstein gradient flow → Langevin particles (escaping the $O(N^d)$
grid trap) → metaball SDF membranes, active inference expected free energy unifying exploration
and exploitation, and a bidirectional preemption protocol ("tais-toi": velocity field zero in
<30 ms). O kept the insight and replaced the unproven continuous renderer with the measured
symbolic IR + living field + Witness.

---

## 6. OSTRAL: dual-plane geometry & hierarchical memory

Distilled in `foundations/ostral-hrm.md`. The southern twin of O asks *what world the model thinks
in*: a black-on-white, grainy (pixel-quantum) **Euclid plane**, point-first, 3D earned through
projection and camera grounding, with **automatic consciousness = understand / keep / reject** over
geometric episodes.

- **Dual-plane corpuscular foundation**: vision and voice are wave at the sensor, corpuscular in
  the mind; visual grain = pixel + Euclid acts, vocal grain = time–frequency patches / Gabor atoms;
  common attention = shared clock `t*` binding both into one event.
- **Mute-first open communication**: finite gesture alphabet (ostension, link, accept/seal, reject,
  `?`) + unlimited figures + teach→test generalization on novel poses; anti-button by principle.
- **L0 / L1 / L2**: pixels are disposable display (L0), entities + relations are truth (L1),
  pose-invariant notions are latent (L2). Never learn from L0 alone. Classical set / SE(2) /
  focus attention inside a session; HRM-shaped H/L hierarchy across sessions and deep search.
- **Measured (DF 001–009, C1–C14)**: point + ink `13`; segment + 2 endpoint relations; Witness
  midpoint P=R=`1.0` (N=50); analytic novel-pose error `0.000000`, blind learner `0.004433`
  (POC-1) and `0.027` (adversarial, no analytic prior); reject memory drops false-propose rate
  `0.225→0.000`; true SE(2) invariant core `[|AB|, query]` fixes C6 from `0.6397` to `1.0000`;
  incidence Witness P=R=`1.0` (N=80); perpendicular foot `0.024`; HRM-stub hit@3 `1.000`,
  memory transfer `0.021`; real canvas clicks E2E `ink=93, keep=1`.
- **Honest limit**: HRM-stub retrieval did not beat flat mean on midpoint error (`0.031` vs
  `0.015`, both under the `0.08` bar) — needs a mixed-skill must-win task in the next phase.

---

## 7. Method rules (measured, enforced)

From `memory/FIELD_SYNTHESIS.md` (LOG/README discipline); violations were caught by the numbers:

1. **Contrasts differ in exactly one variable** (violated 3×: P5 iterations, P7 merged cortices, P9 calibration).
2. **Thresholds calibrated below the analytic fixed point**, or replaced by distributional checks (P2, P10, P13, P14).
3. **The measurement corrects the theory** — when POC and theorem disagree, the POC wins until the theorem is fixed (P1 CFL `2/(8α+β)`, P13 diffusion-in-loop, OSTRAL C6).
4. **Stochastic bricks get multiple runs**, reported as a range, never a lucky point (P8 `+0.10..+0.30`).
5. **Calibration before comparison** — the control must leave room for the effect (P9 `T=60, λ=0.02`).
6. **No claim without a number** — verdict lines printed by deterministic, seeded scripts.

---

## 8. Navigation

| Question | Document |
|---|---|
| Why these laws, what is forbidden, five poles, arbiter | `IDEAS.md` |
| Unified spine you are reading | `RESEARCH.md` |
| How the foundational threads unify | `foundations/README.md` |
| Zero-chrome sheet, two inks, voice, circle-seal, Live physics | `foundations/o-protocol.md` |
| Living field, 3 layers, rest, Laplacian + Hebbian, cortices | `foundations/conscious-field.md` |
| Dual-plane Euclid, mute alphabet, L0/L1/L2, HRM | `foundations/ostral-hrm.md` |
| All 30 measured research phases, literature, open tracks | `memory/FIELD_SYNTHESIS.md` |
| 24 runnable deterministic POCs | `memory/field-pocs/README.md` |
| Law 4 and the unified world model | `self-model/IDEAS.md`, `self-model/RESEARCH.md` |
| Shared-plane visual contract + prototype | `vision/IDEAS.md`, `vision/o-prototype/README.md` |
| Consent boundary and arbiter | `agentic/IDEAS.md` |
